# Tuberculosis burden in Ecuador, 2004–2024 — data and analytical code

Data and code supporting the manuscript:

> **Tuberculosis burden in Ecuador, 2004–2024: a nationwide geographic and altitudinal
> analysis of hospitalization and mortality rates.**
> Ortiz-Prado E, Dávila G, Vásconez-González J, Gaibor-Pazmiño A, Izquierdo-Condoy JS.
> Communications Medicine (COMMSMED-26-2117A, under revision).

Archived in Zenodo: DOI 10.5281/zenodo.25821740

## Contents
- `data/` — de-identified, aggregated analysis datasets (CSV; see `DATA_DICTIONARY.md`).
  No individual-level records are distributed; original public microdata are available
  from INEC (https://www.ecuadorencifras.gob.ec). License: CC BY 4.0.
- `scripts/` — Python analysis code (negative binomial altitude models with spatial
  filtering, segmented Poisson joinpoint analysis, in-hospital mortality logistic models,
  gamma confidence intervals). License: MIT.
- `outputs/` — province- and canton-level rates with gamma (Fay–Feuer) 95% CIs.

## Notes
- Rates per 100,000 population; ICD-10 A15–A19 throughout.
- 2005 hospital discharges were recorded only at the national level; canton/province
  discharge rates exclude 2005.
- This repository supersedes `OneHealthUDLA/tb-ecuador-2004-2024-`, which previously
  hosted the data files only.

## Citation
Please cite the manuscript and INEC as the original data source.
