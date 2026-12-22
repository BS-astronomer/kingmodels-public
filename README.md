# Survival of King-family star clusters after gas expulsion. I. Gas–star segregation and a semi-analytic threshold

Manuscript, figures, analysis code and data tables for

> B. Shukirgaliyev, A. Bissekenov, M. Kalambay, P. Berczik, *Survival of
> King-family star clusters after gas expulsion. I. Gas–star segregation and a
> semi-analytic threshold*, to be submitted to Astronomy & Astrophysics.

The code and data tables here rebuild every figure in the paper.

## What is in the paper

For a King-model cluster whose stars form with a centrally peaked star
formation efficiency (SFE), the residual gas ends up more extended than the
stars. How damaging that gas is when it is expelled is set by a single
dimensionless parameter, the gas harmfulness `eta`. The paper estimates the
SFE needed to survive instantaneous gas expulsion in two independent ways:

| symbol | what it is | result |
|---|---|---|
| `SFE_vir` | global SFE at which the post-expulsion effective SFE reaches an adopted `eSFE_surv = 1/3` | non-monotonic in `W0`, minimum about 0.11 near `W0 = 9` |
| `SFE_DF`  | global SFE at which the frozen distribution function retains a bound fraction `F_b = 0.02` | falls from 0.30 at `W0 = 3` to 0.05 at `W0 = 9`, then stays near 0.02 beyond `W0 = 12` |
| `SFE_crit`| the dynamical threshold of a live cluster | **not computed here**, it needs direct N-body simulations |

Both criteria predict that survivability improves steeply from `W0 = 3` to
`9`. The threshold ratio between these two models, about 2 for the virial and
6 for the frozen-DF criterion, tells them apart. The optimum near `W0 = 9`
belongs to the virial criterion with a constant `eSFE_surv`. Whether it is
real needs a model on the rising branch (`W0 = 12-15`).

## Layout

```
main.tex, main.pdf     manuscript (A&A class files included so it compiles as-is)
references.bib         bibliography (NASA ADS records)
figures/               the nine figures included by main.tex
code/                  analysis pipeline, one directory per stage
docs/figure_data_map.csv   which script and which input produce each figure
```

`docs/figure_data_map.csv` is the fastest way in: for every figure it names the
producing script, its inputs, whether AGAMA is required, and roughly what it
costs to recompute.

## Reproducing the figures

Requires Python 3 with NumPy, SciPy and Matplotlib; the Monte Carlo stages also
need [AGAMA](https://github.com/GalacticDynamics-Oxford/Agama).

Most figures redraw from committed CSVs in seconds, without repeating the
expensive distribution-function work:

```bash
cd code/08_rebuild_paper_figures && python3 rebuild_paper_figures.py
cd code/04_adams_df_boundfraction && python3 plot_df_figures.py
cd code/08_rebuild_paper_figures && python3 replot_fig9_truncation.py
```

`code/REPRODUCTION_GUIDE.md` gives the full stage order and the cost of each,
and `code/build.sh` runs stages 01-08 end to end. The robustness checks
behind Tables 3 and 4 and Fig. 9b are in `code/09_robustness_checks/`. The expensive parts —
the frozen-DF sweep (hours) and the N = 1e5 Monte Carlo grid (~3 h) — are only
needed if the distribution-function machinery itself changes; their outputs are
committed.

## Compiling the manuscript

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`aa.cls`, `aa.bst`, `lineno.sty` and `linenoaa.sty` are the Astronomy &
Astrophysics author package, included here so the source builds without extra
downloads; they are distributed by A&A and remain under their own terms.

## Citing

Please cite the paper. If you use the code or data tables directly, cite
the archived release as well:

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22647121.svg)](https://doi.org/10.5281/zenodo.22647121)

    doi:10.5281/zenodo.22647121

That is the *concept* DOI: it always resolves to the newest archived
version. To pin one release, use the version DOI shown on its Zenodo page.
