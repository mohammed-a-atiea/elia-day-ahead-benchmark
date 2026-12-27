# Building the manuscript

The paper is one LaTeX source, `main.tex`, with seventeen table fragments in `tables/` and ten
figures in `figures/`.

## Command

    cd manuscript
    SOURCE_DATE_EPOCH=1641013200 pdflatex -interaction=nonstopmode main.tex
    SOURCE_DATE_EPOCH=1641013200 pdflatex -interaction=nonstopmode main.tex

Two passes, the second to resolve the table and figure numbers. There is no BibTeX run: the
bibliography is a `thebibliography` environment inside `main.tex`.

## The two versions

The author block is a flag in the preamble:

    \anonymizedfalse   % named version
    \anonymizedtrue    % blinded version

`\anonymizedtrue` drops the author block and the repository URL and swaps the availability wording
for the blinded submission. Nothing else in the source changes, so the two builds differ only in
those places and both come from this one file.

## Reproducibility

With `SOURCE_DATE_EPOCH` set as above, two runs of the same source produce byte-identical PDFs. That
was checked by copying the source into two separate directories, building each twice, and comparing
checksums; the PDF creation date is taken from the epoch, not from the clock.

## Packages

A standard TeX Live installation, nothing extra: `fontenc`, `inputenc`, `mathptmx`, `geometry`,
`amsmath`, `array`, `natbib`, `graphicx`, `url`. The `float` package is deliberately not used: Table
11b is placed with `[!htbp]`, because `float.sty` is not in every installation and a missing package
stops the build.

## The fragments and the figures are generated

`tables/*.tex` are written by `code/tables.py`, `code/tables_v8_std.py` and `code/tables_v8.py`, and
the first line of each fragment names the script and the result file it came from; `code/table_map.py`
checks that mapping against the tree. The figures come from `code/fig1_v8.py`, `code/figures_paper.py`,
`code/fig3_v8.py`, `code/figs_v8.py` and `code/figs_cost_v8.py`. Regenerate both before building if
the results have changed: the build reads the fragments and the figures as they are and does not
produce them.

## One figure file is not byte-reproducible

`figures/fig0_framework.png` is the file the paper uses, and it is reproducible. The SVG beside it is
not: matplotlib writes a random clip-path identifier into the SVG on every run, so the file changes
byte for byte each time even though the drawing does not. It is regenerated rather than reproduced,
and should not be held to a hash. Nothing in the paper reads it.

## What is not in the tree

The built PDF is not committed, so the repository carries the source and not the output. Neither is
anything LaTeX writes on the way: `main.aux`, `main.log` and `main.pdf` are ignored by `.gitignore`.
