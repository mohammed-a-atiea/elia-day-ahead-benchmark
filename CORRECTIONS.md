# Corrections

What changed between versions of this manuscript, and why. Each statement below was checked
against the build it describes, and each superseded string was searched for in the source of that
version, so that an entry here means the change is in the document rather than intended.

## V4 to V7

These rounds corrected the first draft against the comments it drew before submission. The corrections that survived
into V8 are:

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

## The regime rank correlations before and after the information-set correction

The paper reports, in Section 5.8 and Table 12b, the rank correlation between accuracy and cost
inside each spread regime. The corrected pipeline gives -0.257 and -0.543 over all six schedules,
+0.300 and -0.300 over the five that exclude frozen persistence, and +0.800 and -0.800 over the four
that exclude both persistence rows. The earlier pipeline, whose results this file supersedes, gave
-0.371 and +0.371, +0.100 and -0.100, and +0.400 and -0.400 in the same order. The sign flip the
section describes is present in both pipelines for every subset that excludes the frozen-persistence
schedule; with all six rows it is absent after the correction, because that schedule's bias falls
from 725 and 820 MW to 148 and 291 MW and it moves from last in the positive regime to second.
Exact two-sided permutation p-values for the corrected values are 0.658 and 0.297, 0.683 and 0.683,
and 0.333 and 0.333.

## The clear-sky tercile decomposition

The tercile sentence in Section 5.2 now reports values produced by code/tercile_decomposition.py from
the shipped tree: 4,471 hours with a clear-sky envelope above 500 MW, terciles of 1,490, 1,490 and
1,491 hours, and megawatt gains of 43.5, 125.9 and 229.2 in the corrected pipeline. The earlier
version of this paper printed 4,470 hours, terciles of 1,489, 1,493 and 1,488, and gains of 42, 122
and 272 MW. Those earlier values could not be reproduced from the shipped tree: reconstructing the
envelope through the feature file gives 4,456 hours and gains of 44.2, 122.9 and 273.9, and taking it
from the assembled hourly file gives 4,471 hours and 42.6, 122.5 and 273.9 in the earlier pipeline.
Both reproduce the printed direction and order of magnitude and neither reproduces the printed counts
exactly, so the printed counts are superseded by the ones the tree can make. The definition now used
is stated in the sentence itself: terciles of the clear-sky envelope taken from the assembled hourly
file, in equal thirds of the hours whose envelope exceeds 500 MW.

## The boosting arm of Table 7 was not the arm costed in Table 9

The row for gradient boosting in Table 7 was produced by code/boosting_components.py, which until this
correction fitted a plain GradientBoostingRegressor with 300 trees, depth 3, a learning rate of 0.05 and
subsampling, while Section 4.5 states, and code/settle_boosting.py and code/tables_v8_std.py both use,
histogram-based boosting with 400 iterations, a learning rate of 0.06 and 31 leaves. The two are different
arms. The Table 7 row printed 744.9, 760.8 and 693.8 MW, and the note under the table tried to reconcile
those component errors with the 1,150.1 MW net-load error of Table 9; that reconciliation cannot be made,
because the components give 1,101.7 MW in net terms and the costed arm gives 1,142.8. The producer now uses
the configuration Section 4.5 states, so the row of Table 7 and the row of Table 9 are the same arm. The
Table 7 row is now 784.3, 789.0 and 718.1 MW, and the note's decomposition is regenerated from the same
fit: component errors 784.3, 789.0 and 718.1, covariances 194,240, -5,885 and -35,272 MW squared, sum of
squares 1,753,259, net-load error 1,142.806 MW, which is the value Table 9 reports to the decimal. The
decomposition ships as results/boosting_net_decomp.csv, written by code/boosting_components.py.

## The multi-task interaction, the seed share and the pairwise count

Three numbers in Section 5.3 and Section 5.6 were carried over from the earlier pipeline and do not
reproduce from the shipped tree.

The interaction between the two representations on the photovoltaic target printed -226,760 MW squared
with an interval of [-338,285, -124,335] and "negative in ten of ten seeds". The shipped per-seed file
gives -206,345 MW squared, a two-dimensional bootstrap interval of [-317,286, -100,001] and nine of ten
seeds negative. With the weather block the same interaction is -8,379 [-60,155, 46,665], which does not
exclude zero, and neither main effect resolves there either; the printed "it remains resolved with the
weather block at -44,411 [-79,734, -4,014]" is withdrawn. The computation now ships as
results/mt_interaction_block168.csv, written by code/bootstrap_2d.py.

The seed share of the bootstrap variance printed "0.37 to 0.91 with a median of 0.46". The rebuilt
bootstrap gives 0.26 to 0.92 with a median of 0.65 at 168-hour blocks; the earlier figure of 0.49 is the
median of the file in the pre-rebuild tree, which is superseded.

The pairwise settlement comparison printed "all 21 pairwise comparisons ... resolves six, and all six are
a schedule against perfect foresight. Not one pair of models is separable". With the operator row in the
table there are 28 comparisons, ten resolve, seven of them against perfect foresight, and three between
schedules: frozen persistence against same-hour persistence (43.4 million euro), frozen persistence
against the operator reference (-70.0) and the single-task network against the multi-task net (9.8). The
text now states those three instead of claiming that no pair separates.

## The IFS halves do not leave a gap

Section 4.9 reported that the two halves of the test block recombine to 733.3 MW on wind against the
table's 735.1, and read a 1.8 MW shortfall into that. The recombination was computed as a linear average
of root-mean-square errors, which is not how root-mean-square errors combine. Weighted in quadrature at
the 57.3 and 42.7 per cent shares the halves give 735.2 MW on wind and 671.2 on load, against 735.1 and
671.1 in Table 7. There is no gap and no inference to draw from one; the sentence now says the halves are
consistent with the block value.

## Numbers that were right but had no producer

The index-domain screen of Section 5.5 quoted 421 exceedances, 346 hours clipped at the 1.2 cap and a
maximum index of 18.9, none of which appeared in a shipped result file. code/feasibility.py now writes
them to results/feasibility.json and reproduces all three exactly, so the values stand.

## The operator's information advantage

Section 5.6 described Elia's wind and photovoltaic forecast as being at "the same clock hour as our
anchor". It is the 11:00 vintage and the anchor is the interval labelled 10:00, and the load forecast is
the 18:00 vintage. The operator's products are issued one and eight hours after the last interval the models
read, so every target gives the operator an information advantage and no accuracy comparison against that
row is at parity. The paragraph, the abstract and the docstring of code/build_elia_reference.py are
corrected.

## What the third referee's asks added

A third report asked for an availability table, a derivation, a ramp table, the clipping shares, a
sensitivity that drops the misaligned spatial hours, a weaker stale-run claim, an explicit treatment
of multiple comparisons, two justifications and two provenance repairs. All of it is new material or
new numbers; nothing already published changes.

- Table 2c is the availability table: one row per feature family, with the interval the timestamp
  labels, when that interval ends, when the value is available, what the source publishes, and the
  margin to the 12:00 gate. The publication column carries the facts established in the earlier
  verification: Elia's measured series are published daily, load refreshed through the mid-morning of
  the following day and wind and solar the previous day; near-real-time series exist at five-minute
  resolution with a lag of 12 to 45 minutes and are not used here; the weather run is available four
  to six hours after 00Z, which leaves a margin of four to seven hours to the gate, four to six
  in summer and five to seven in winter.
- Table 10 puts ramp and calm hours side by side for each schedule. `ramp_cost_denominator.py` now
  also writes the hours, the mean absolute spread, its standard deviation and the mean absolute error
  for each regime, and the table is generated from that file.
- The back-transformation of Section 5.2 is now decomposed: 346 hours (1.24 per cent of the 27,964
  daylight hours) exceed the 1.2 clip and carry 92.8 per cent of the squared error, 206 hours (0.74
  per cent) fall below the 1 MW threshold and carry 7.2 per cent, and the remaining 27,412 hours
  reproduce realised output exactly. Total reconstruction error 2.62 MW. Written by
  `feasibility.py` to `results/feasibility.json`.
- The spatial comparison is recomputed without the 626 hours whose extra-point value comes from a run
  two days before delivery. Ridge: 204.8 MW gain over the full block and 207.3 without them. Network:
  275.6 and 279.7. Capacity-weighted variant: 187.5 and 190.1 for ridge, 234.0 and 237.7 for the
  network. The sign and the size survive, so the paper no longer claims the misalignment can only
  have hurt it. All four pairs describe the pre-re-index alignment and should not be quoted as
  current. The re-indexing recorded under "V19 to V23" below gives the full-block gains, 205.9 MW for
  ridge and 279.9 for the network, and Section 5.7 prints the same comparison without the 626 hours at
  205.5, 281.2 and 186.5 MW against full-block 205.9, 279.9 and 186.9 for ridge, the network and the
  capacity-weighted ridge. The capacity-weighted network is not printed in that paragraph;
  `results/spatial_wind_nn_union.csv` and `results/spatial_wind_nn_union_clean.csv` give it as
  247.5 MW over the full block and 249.2 MW without the 626 hours, replacing the 234.0 and 237.7
  above.
- Table 6b carries the interval on the root-mean-square change beside the interval on the
  mean-squared change for every cell, and Section 5.3 states why the correction is stated rather than
  applied.
- Provenance: Table 5c's first column heading read "Clear-sky ceiling" and could be mistaken for a
  data row; it is now "Ceiling", and its provenance line says that the Change column is computed in
  the generator. Table 7's line now names `results/boosting_components.csv` as the source of its
  three boosting cells.

## Table order and widths

The third referee's reading copy had Table 12 printing before Tables 10 and 11, and Tables 3 and 9
running past the right margin. Both are layout defects of this version and both are fixed here; no
number changes.

- The ramp table was added in Section 5.6, between Tables 9 and 10, but was numbered 12. Every table
  number now follows the order in which the tables are first cited: the ramp table is Table 10, the
  spatial input table is Table 11, the spread-regime table is Table 12 and the rank-correlation table
  is Table 12b. The fragments, the mapping in `table_map.py`, the README table map and the running
  text are renumbered to match; the fragment file names are unchanged, so `v8_tab12_ramp.tex` is
  Table 10 and `v8_tab_regimes.tex` is Table 12.
- Table 3 was 25 points wider than the text block and Table 9 was 69 points wider. Table 3's columns
  are narrowed from 1.8 + 4.5 + 4.5 + 4.5 cm to 1.7 + 4.2 + 4.2 + 4.2 cm, and Table 9 is set at
  scriptsize with a 4.0 cm schedule column and the row labels shortened to the form the running text
  uses. Both are checked as page images, not only against the log.
- Four floats appeared before the sentence that cites them: Tables 2b and 2c, Table 5b (cited only
  from another table's note) and Table 6c. Each now has a citation in the running text ahead of the
  float, and Figure 8 is moved below the paragraph that discusses it.

## V19 to V23

Five rounds of correction against referee reports. One line per change, each checked against the
build it describes.

- Tercile decomposition: Section 5.2 prints 4,471 hours with an envelope above 500 MW, terciles of
  1,490, 1,490 and 1,491 hours and gains of 43.5, 125.9 and 229.2 MW, the values
  `tercile_decomposition.py` produces; the earlier counts of 1,489, 1,493 and 1,488 and the 272 MW
  gain could not be reproduced from the tree and are superseded by the entry above.
- Bias convention: Table 9's bias is the mean of realised minus scheduled net load, so a positive
  value means the schedule is short, and the seven schedules of `settlement_gate.py` were re-signed
  to that convention.
- Boosting bias: `settle_boosting.py` still computed the mean the other way round, so Table 9
  printed minus 147.2 for the boosting row while the other seven had flipped. The script now
  computes realised minus scheduled and the row prints plus 147.2. No sentence quoted the boosting
  bias, so no claim moved with it.
- Figure 5's ratio: the caption gives the block maximum as 0.860 of the capacity installed at the
  hour and the full-record maximum as 0.889, replacing a single 0.838 that matched neither.
- Table 9's note: the deviation convention is cited to Section 4.8, where it is defined, and not to
  Section 4.5, which is hyperparameters.
- Weather margin: Table 2c's weather rows give the margin to the gate as four to seven hours, four
  to six in summer and five to seven in winter. This log's earlier "eleven-hour margin" was wrong
  and is corrected in the entry above.
- Equivalence claim: the sentence is scoped to the four schedules it is true of and names them, and
  the largest point difference among them is 16.1 million euro, 0.22 per cent. An earlier version
  said 9.8, which is the single-task network against the multi-task net and not the largest gap
  among those four. The four are labelled "the four non-persistence schedules", because one of them
  reads no weather block and "weather-driven" contradicted the list it introduced.
- Table 8's ramp row: the p99 of the signed hourly net-load change is 1,372 MW/h, and the row's
  denominator is the 53,184 hours with a defined change.
- Section 5.3's hour set: the tercile sentence states its own denominator, 4,471 hours with an
  envelope above 500 MW taken from the assembled file, a subset of the 4,683 daylight hours with an
  envelope above 100 MW that Figure 5 plots.
- Table 5b's note: the seed spread quoted beside the wind changes is 224.3 MW on the long-window
  perceptron arm and 36.4 on the short-window arm, the standard deviation of the paired per-seed
  change, the convention of Table 6's Seed sd column.
- Section 4.6.1's windows: the offshore exceedance is 16 hours in one October 2020 episode on the
  assembled file, and the per-component register check on the raw Elia publication gives 30 hours
  offshore at most 17.2 per cent over on 8 May 2019, 157 hours for Flanders/Elia at most 2.52 times
  over the eight days to 1 March 2018, 3 hours for Wallonia/Elia and one for Flanders/Dso, with the
  register stepping up the same day or the next in each case.
- Widest-interval scoping: the widest interval among the 21 pairs that exclude perfect foresight is
  named (same-hour persistence against ridge without weather, minus 17.1 million euro,
  [-141.7, 72.6]) beside the widest in the table overall (ridge without weather against perfect
  foresight, [25.4, 307.7]), so the 16.1 million euro point is not read as the widest difference in
  cost.
- Settlement file sign: `settlement_gate.py` writes the same bias convention as the rest of the
  paper, and `results/settlement_gate.csv` carries eight rows, including the frozen-persistence arm,
  with schedule names that join to `settlement_gate_two_stage.csv` row for row.
- Fragment count: `main.tex` inputs nineteen table fragments, which is the number the
  data-availability paragraph states.
- `tables/v8_tab12.tex`: the quarter-hourly settlement table from an earlier version is still
  generated and shipped, and the README producer table now says that it is not part of the paper.
- Frozen-persistence decomposition: Section 5.8 and Table 12 print the bias part and the demeaned
  part of the schedule-dependent term, and the two add to the printed total for every row. The paper
  no longer says frozen persistence's cost is dominated by its bias: the demeaned part is the larger
  of the two for every schedule in both regimes, and the demeaned part is described as a sum of
  centred products rather than as a covariance.
- Spatial vintage: `spatial_wind.py` and `spatial_wind_nn.py` read each delivery hour from the 00Z
  run of the previous local day, with the mapping made on the local date so that a daylight-saving
  transition cannot shift it, and every one of the 9,361 test hours and 4,799 training hours is
  covered. The gains are 205.9 MW for ridge and 279.9 for the network; the earlier 204.8 and 275.6
  came from an alignment keyed to the UTC date of the run, which read a staler run in 626 hours and
  lost one hour at the March transition.
- Spatial intervals: `spatial_bootstrap.py` writes paired seed and moving-block intervals for the
  spatial differences to `results/spatial_bootstrap.csv`; the five-point gain is 205.9 MW with a
  block interval of [-227.6, -184.0] for ridge and 279.9 with [-303.8, -253.4] for the network.
- Wind inverse reconstruction: `wind_inverse_reconstruction.py` takes observed power through the
  curve and back and writes the residual and the domain counts to
  `results/wind_inverse_reconstruction.json`; the residual is at most 3.3e-12 MW over 53,185 hours,
  no hour is negative, one is zero-output, and none exceeds nameplate.
- Gate feasibility: Section 4.1 and the notes to Tables 4 and 9 mark the 24-hour persistence row as
  retrospective and name the 168-hour seasonal naive, which is available at every delivery hour, as
  the feasible reference; Section 5.1 gives the learners' skill against that reference as well as
  against the 24-hour row.
- Operator row: Section 5.6, the Table 9 caption and the abstract state that the 18:00 load vintage
  is issued six hours after the gate, so the operator's net-load schedule is not gate-feasible and
  its cost rank is illustrative.
- Section 4.8's extracts: the test-period extract runs 23 hours past the block rather than a day, and
  the Validated-status filter applies to the imbalance extract only, since the day-ahead series comes
  from the ENTSO-E A44 export and carries no Elia quality status.
- Section 4.6.1's capacity: the capacity the models read is the monthly register interpolated between
  samples, as Section 3 states, and the sentence that called it a same-timestamp lookup is
  corrected.
- Table 2c's product row: the margin cell says that the daily product is published after the gate,
  which is what the table's note already conceded.
- Section 7's price history: the archive's exported day-ahead series begins on 1 January 2025, which
  is why no earlier spread can be computed from it; the source series is longer, and a replication
  would need schedules for those hours as well as prices.
- Novelty: the contribution sentence is hedged to "to our knowledge".
- README: the claim that the tree ships `main.pdf` is removed, because it does not; the producer
  table gains rows for `spatial_bootstrap.py`, the spatial prediction archives,
  `wind_inverse_reconstruction.py` and `settlement_regimes_decomp.csv`.
- This log: "one and six hours" for the operator's products becomes "one and eight", matching the
  manuscript's arithmetic.

## V24

- Section 5.1's skill sentence named the learner order once for three lists; the order is now given
  per target, since wind and photovoltaic production sort differently from load. No value changes.
- Section 5.8's "the bias part changes sign with the regime for every schedule" was false for the
  lag-24 row, whose bias part is +1.2 and +0.1; five of the six change sign.
- "Frozen persistence is the only schedule with a positive bias" is now "the only schedule whose
  bias is positive in both regimes", in Section 5.8, the abstract, contribution 5 and the
  conclusion, because the lag-24 bias is positive in the positive-spread regime.
- The Discussion sentence that called frozen persistence "a schedule whose cost is a bias" is
  replaced by the mechanism of Section 5.8, so the two no longer disagree.
- The ramp definition read "at or above 740 MW per hour", which counts 1,875 hours rather than the
  1,872 the table reports; the rule is the top quintile and the threshold is 740.2, so the text now
  says "above 740 MW per hour".
- The wind-inverse reconstruction sentence now says what the round trip establishes (the
  implementation matches the stated definition) and what it does not (that the curve describes the
  fleet).
- Reference 6 was checked for a volume and an article number after registration: Crossref returns
  neither, Europe PMC has no record, and the publisher's page shows "Published: 20 December 2026"
  with no volume or article number. The entry is left as it stands, and this line records that the
  check was made rather than missed.

## V25

- Section 5.8 called the demeaned part "a sum of centred products and not a covariance" while Sections
  4.8 and 5.6 and the Discussion call the same object a covariance three times. One word now covers
  all four: Section 5.8 defines it as the covariance term in its unnormalised sense, a sum of centred
  products in million euro and not divided by the number of hours, and the other three stand.
- The DOCX is generated from the same source with every formula as plain Unicode text and no OMML
  objects, and with an explicit grid on every table. No number changes.

## V26

- Section 5.8's "used in its unnormalised sense throughout" becomes "for this term", because Section
  4.7 uses the word in its normalised sense, where the covariances are means of products.
- The DOCX converter is corrected on five points: every table row carries `cantSplit` so no row breaks
  across a page, the quarter-hourly identity of Section 5.6 renders with its brackets and overbars
  instead of a collapsed expression, the ratio in Table 10 is restored, the keywords line is emitted,
  and the `\ifanonymized` conditionals are resolved so that the data-availability paragraph and the
  keywords appear in both variants. The formula-to-Unicode conversion and the table grids were
  already in the V25 DOCX. No number changes.

## V27

- Section 7 said the drop-626 gains move "under one megawatt in each case", which is false for the
  network, where 279.9 to 281.2 is 1.3 MW; it now says "by at most 1.3 MW".
- Section 5.6 called the 79.9 to 153.0 million euro perfect-foresight gap "the only difference of any
  size"; it is now the largest difference in the table and the only one that is resolvable for every
  schedule, with the three resolved pairs that do not involve perfect foresight named at 43.4, minus
  70.0 and 9.8 million euro. Checked against `results/settlement_gate_pairs.csv`.
- Section 5.7 now says what separates the two spatial variants: the first gives each of the five
  points its own block of columns and coefficients, the second collapses them into one aggregate.
- Section 4.6 states that the physics transformation is applied to the inputs as well as to the
  target, so a model whose own target is load still reads transformed wind and photovoltaic columns,
  and gives the single-task load arm's 519.2 to 504.3 MW as the evidence; checked in
  `code/mlp_multitask.py` and `code/mt_gate.py`.
- The spatial bullet under "What the third referee's asks added" named values from the pre-re-index
  alignment as superseded without saying what replaces them; it now names the full-block 205.9,
  279.9 and 186.9, the drop-626 205.5, 281.2 and 186.5 that Section 5.7 prints, and the
  capacity-weighted network's 247.5 and 249.2, which the paper does not print and the two
  `spatial_wind_nn_union` result files do.
- `BUILD.md` said the delivered PDF was built with the epoch unset and therefore carries its real
  build date. The delivered file is the epoch build, CreationDate and ModDate both
  `D:20220101050000Z`, and that is why a clone of the archive reproduces it byte for byte.

## V28

- The abstract's operator sentence is split in two: the rank-correlation sentence ends where the
  operator's forecast is introduced, and the operator gets its own sentence giving its accuracy, its
  issue time relative to the information the models read, and its cost rank. No number changes.
- Section 5.7's cross-point dispersion was called "a spread", which is the word the paper uses
  throughout for the day-ahead to imbalance price spread; it is now the cross-point range, defined in
  the same clause as the difference between the highest and the lowest of the five points.

## V29

- Section 5.7 called the weighted variant a capacity-weighted mean of the five points. In
  `code/spatial_wind.py` it is a mean of the four extra points only, offshore and onshore weighted by
  Elia's hourly capacity, with the centroid speed dropped from the feature list; the cross-point
  range is over all five. The clause and the qualification that follows it now say so.
- The abstract's operator sentence takes a conjunction in place of the comma splice.

## V30

- The snapshot timing is stated once, and every place that gave it now agrees. Section 4.1 said the
  snapshot was taken "two hours before the gate closure" and, in the same paragraph, that Elia
  stamps each record with the start of its interval, so that the record labelled 10:00 covers 10:00
  to 11:00. Both cannot hold: if the record labelled 10:00 is the last one included, the data end at
  11:00, one hour before the 12:00 gate, and the two hours is the distance to the label and not to
  availability. The paper now says the snapshot is the set of intervals labelled 10:00 local and
  earlier, that its last label sits two hours before the gate and the data it carries end an hour
  before it, and the UTC sentence gives both offsets: that interval is labelled 08:00 in Belgian
  summer time and 09:00 in winter time and completes at 09:00 and 10:00, an hour before the gate at
  10:00 and 11:00 UTC. The same correction runs through the Introduction, contribution 1, the
  Figure 1 caption, Section 4.2 and the two Table 2b rows, which read "10:00 on the day before
  delivery, complete at 11:00, one hour before the gate". Table 2c needed no change: it already
  gave the interval, its end at 11:00 local and a one-hour margin. No feature, no data and no table
  value changes, because `code/build_features.py` takes L as the interval labelled 10:00 local
  throughout, and `code/tables.py` reproduces the fragment byte for byte.
- Section 4.1's corroboration sentence coordinated a finite clause with a bare noun phrase: "since the
  earliest load record Elia publishes is 2014-12-31T23:00Z, which is 2015-01-01 00:00 in Brussels, and the
  quarter-hourly series step at :00, :15, :30 and :45", where the second half could be read as having no
  verb. It is now two sentences, the second reading "The quarter-hourly records are stamped at :00, :15,
  :30 and :45." Tables 2b and 2c sit at the top of page 8 in the named build and the paragraph resumes
  below them, so the page break was landing inside that sentence and leaving a lower-case fragment; it now
  falls at the sentence end. The blinded build carries the same words and reads continuously at that point,
  because the author block on its first page shifts the text by three lines.
- `code/build_elia_reference.py`'s docstring gave the 11:00 vintage as "one hour after the last interval the
  models read", which is the label-based reading Section 5.5 no longer uses. It now says the product is
  issued at the instant that interval completes. No number changes.
- Section 4.9's publication margin was stated for one offset. The 00Z run is published four to six
  hours after 00 UTC, which is four to six hours before the summer gate at 10:00 UTC and five to
  seven before the winter one at 11:00, so "more than four hours before the gate closed" becomes
  "at least four hours in summer and at least five in winter".
- Section 5.5 gave the operator an information advantage "on every target and not only on load",
  and said the wind and photovoltaic margins were measured against a handicap. On the vintages the
  paper itself records, that is false for those two targets: Elia's `dayahead11hforecast` for wind
  and for photovoltaic production is issued at 11:00 on the day before delivery, which is the
  instant the last interval the models read completes, so it reads no later measurement than they
  do. Only the 18:00 `dayaheadforecast` for load is later, and by seven hours rather than eight.
  The paragraph now gives the two issue times as offsets from the completion of that interval,
  keeps the row's non-feasibility on the load vintage, and says that the wind and photovoltaic
  margins are between products of the same vintage while the load margin is not. No number
  changes: 405.9, 357.8 and 368.0 MW against 465.2, 735.1 and 594.3.
- The abstract's operator sentence said the forecast "is issued one hour and eight hours after the
  information our models read and is therefore not gate-feasible", which was wrong twice: an hour
  after the label is the instant the interval completes, and the non-feasibility comes from the
  load vintage alone. It now reads "its load vintage is issued six hours after the gate closure, so
  it is not gate-feasible", and keeps its accuracy and its sixth-of-seven cost rank. The conclusion
  and the Table 9 caption were checked and carry the load vintage only, so neither needed a change.
- The feature layer was described in Section 3 and in the Figure 1 caption as holding "only
  information available at the gate closure". Section 3's own paragraph discloses that the measured
  series are validated historical values and that the protocol fixes the index and not the vintage,
  so the layer holds only information dated at or before the gate closure, and both places now say
  that. The vintage limitation stays where it already was.
- Section 4.3 defines frozen persistence: it holds the value at L for every delivery hour, reads
  nothing later than the snapshot and is feasible at the gate. The name was carried in every
  settlement table, and in the new five-schedule ranking, without ever being defined in prose.
- Section 5.6 and the exact-permutation paragraph carry a third rank correlation beside the two
  they had: minus 0.400 over the five schedules that are gate-feasible, frozen persistence, ridge
  with and without weather and the two neural nets, with an exact two-sided permutation p-value of
  0.517 over the 120 orderings, 62 of which are at least as extreme as the observed value. The
  error and cost columns are the ones the existing pair uses, `net_rmse` and `TOT` in
  `results/settlement_gate_two_stage.csv`, and the enumeration is the one Table 12b already uses:
  720 orderings for six schedules, 5,040 for seven, 120 for five. The six included same-hour
  persistence, which Section 4.3 reports as retrospective, and the seventh row is the operator's,
  which is not gate-feasible; over the feasible set the correlation keeps its sign and loses
  magnitude, so the abstract is unchanged. `code/table11b.py` now prints all three whole-block
  values, so the two the paper already quoted are reproducible from the archive rather than stated
  only in the text.
- The DOCX is not rebuilt for this version. The converter that produced the V25 to V29 DOCX is not
  in the archive and was not available to this build, so the two PDFs are the artefacts of V30 and
  the DOCX will have to be rebuilt before submission.
