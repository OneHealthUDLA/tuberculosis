# Tuberculosis burden in Ecuador, 2004–2024 — analytical code

Code for the analyses in: "Tuberculosis burden in Ecuador, 2004–2024: a nationwide geographic
and altitudinal analysis of hospitalization and mortality rates" (Communications Medicine,
COMMSMED-26-2117A revision).

## Data
Individual-level mortality and hospital-discharge microdata are publicly available from INEC
(Estadísticas Vitales and Egresos Hospitalarios; www.ecuadorencifras.gob.ec). Processed
canton-level datasets accompany the manuscript as supplementary data.

## Scripts (Python 3.10; pandas, statsmodels, libpysal, esda, pyreadstat, scipy)
- 01: Negative binomial regression of canton TB death counts (log person-years offset),
  overdispersion assessment, Moran's I on residuals (KNN weights, k=6; sensitivity k=4-8).
- 02: Spatial negative binomial model via Moran eigenvector spatial filtering (ESF).
- 03: Segmented Poisson joinpoint analysis with profile-deviance CIs for breakpoint location
  and parametric-bootstrap LRT accounting for data-driven breakpoint selection.
- 04: Quasi-Poisson scaling of APC confidence intervals.
- 05: Individual-level logistic regression of in-hospital mortality among TB discharges
  (age group, sex, health sector, region, period), sample audit and 2015-2024 sensitivity.
- canton_centroids_INEC_DPA.csv: canton centroids (INEC DPA codes; source: INEC cartography
  via ArcGIS/geoBoundaries) used for spatial weights.

## Outputs
Gamma (Fay–Feuer) 95% CIs for province- and canton-level crude rates.

License: MIT. Contact: Esteban Ortiz-Prado.
