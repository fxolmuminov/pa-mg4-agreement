# PA-MG4 vs. core density: equivalence testing and one-parameter offset calibration

Code and data for the paper "Agreement of an Electromagnetic Density Gauge with Asphalt Cores: Equivalence Testing and Cross-Validated One-Parameter Offset Calibration" (ICAIIT, Vol. 15, Issue 2).

## Contents

analysis.py: full analysis (Bland–Altman limits with confidence intervals, paired t and Wilcoxon tests, TOST, bootstrap, section-level sensitivity analysis, ICC with confidence intervals, leave-one-out and leave-one-section-out calibration, decision confusion matrices with false-acceptance rates, Bayesian offset updating and core-number planning, held-out validation of the acceptance guard band, laboratory comparison).

field_data.csv: 24 field points on 4 road sections with section ID, layer thickness, core density, plant mixture density and the five individual PA-MG4 readings per point, g/cm3.

lab_data.csv: 10 laboratory specimens with the sector-compactor reference density, PA-MG4 reading and GOST 12801-98 specimen density, g/cm3.

results.json, revision_results.json and revision2_results.json: all numbers reported in the paper (revision2_results.json holds the round-2 review analyses). figures/: Figures 1–3, 300 dpi.

## Run

Requires Python 3.10 or later. Install the dependencies with pip install -r requirements.txt and run python analysis.py in this folder. The random seed (20261207) is set in the script. Results are written to the working directory and figures/.

## Licence

Code: MIT. Data and figures: CC BY 4.0.

## Citation

See CITATION.cff and the Zenodo DOI of this release (all versions: https://doi.org/10.5281/zenodo.25649012).
