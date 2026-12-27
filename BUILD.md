# How the PDF in `manuscript/` was built

The delivered PDF is reproducible from the source in this archive under the environment
recorded here. Everything below is what was actually used, not a recommendation.

## TeX

    pdfTeX 3.141592653-2.6-1.40.22 (TeX Live 2022/dev/Debian)
    kpathsea version 6.3.4/dev

No extra LaTeX packages beyond a standard TeX Live 2022 installation are required. The
document loads `inputenc`, `fontenc`, `mathptmx`, `geometry`, `natbib`, `amsmath`, `array` and
`graphicx`, all of which ship with it.

## Build

From `manuscript/`:

    SOURCE_DATE_EPOCH=1641013200 pdflatex -interaction=nonstopmode main.tex
    SOURCE_DATE_EPOCH=1641013200 pdflatex -interaction=nonstopmode main.tex

Two passes, no bibtex run: the reference list is written out in `main.tex`. With the epoch
above the PDF's CreationDate and ModDate are both 2022-01-01 05:00:00 UTC, and the file then
carries no other build-varying field, so two builds under this TeX installation are byte-identical.
The PDF delivered with this archive is that epoch build and not a clock-dated one: its
CreationDate and ModDate both read `D:20220101050000Z`, which is why a clone of this archive under
the same TeX installation reproduces the delivered file byte for byte.
Builds on a different TeX installation are expected to differ in the embedded font subsets even
when the text and the layout match.

The anonymized build is the same source with `\anonymizedfalse` changed to `\anonymizedtrue`
on the line after `\newif\ifanonymized`, and the same two passes.

## Python

The exact versions that produced the delivered tables and figures are pinned in
`code/environment.txt`, and `code/config.py` and every script in `code/` run under them
unchanged. `scikit-learn` is required by `tables_v8_std.py` and `ceiling_sensitivity.py`, which
fit ridge regression and histogram gradient boosting to produce Tables 4, 7 and 5c; without it
those three fragments cannot be regenerated, although the other eleven can.

## What is not pinned

The NWP series is re-downloadable from the request recorded in `data/nwp_gate_provenance.jsonl`,
which holds one record per run with its endpoint, model, run, URL, HTTP status and retrieval time, but
the service does not guarantee bit-for-bit identical responses, so a re-download reproduces the
archived series to the tolerances reported in Section 4.9 and not exactly.

Three things are not in the archive, matching the availability statement in the paper: the four
raw quarter-hourly Elia measurement extracts, which are large and must be re-downloaded from the
Elia portal under the dataset, field and aggregation that `code/build_dataset.py` lists; the
intermediate prediction dumps that no shipped script reads; and the diagnostic scripts that
produce nothing the paper reports.
