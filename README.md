# PA-MG4 vs. core density: agreement analysis and one-point calibration

Code and data for the paper "Statistical Assessment of the Agreement Between an
Electromagnetic Asphalt Density Gauge and Cores in Non-Destructive Density Testing,
with a One-Point Calibration Model" (submitted to ICAIIT, Vol. 15, Issue 2).

## Contents
- `analysis.py` – full analysis (Bland–Altman, paired t / Wilcoxon, TOST, bootstrap,
  ICC, leave-one-out and leave-one-section-out calibration, K-based decisions, lab comparison)
- `field_data.csv` – 24 field points (4 road sections): layer thickness, core density,
  plant mixture density, five PA-MG4 readings per point (g/cm3)
- `lab_data.csv` – 10 laboratory specimens: sector-compactor reference, PA-MG4, GOST 12801-98 specimen
- `results.json`, `revision_results.json` – numbers reported in the paper (revision: ICC CIs, section-level analysis, LOSO folds, decision confusion matrices, Bayesian core planning); `figures/` – Figures 1–3 (300 dpi)

## Run
```
pip install -r requirements.txt
python analysis.py
```
Random seed for bootstrap: 20261207 (set in the script). Output files are written to
the working directory and `figures/`.

## Licence
Code: MIT. Data and figures: CC BY 4.0.

## Citation
See `CITATION.cff` (update with the DOI after the Zenodo release).
