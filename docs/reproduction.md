# Reproduction Workflow

This repository is set up so that tests, benchmark checks, scan CSVs, and paper figures can be regenerated from scripts.

## A. Quick Validation

```bash
pytest -q
```

## B. One-Point and Benchmark Checks

```bash
python scripts/checks/check_mathematica_benchmark.py
python scripts/checks/check_boltzmann_eta3_point.py
```

These commands validate the MSbar Green's-function matching conventions and the full Boltzmann relic calculation at the eta3 benchmark point.

## C. Enhancement and Resonance Diagnostics

Useful diagnostic scripts include

```bash
python scripts/checks/check_eta_resonance_scan.py
python scripts/checks/check_mini_grid_factorisation.py
python scripts/figures/plot_one_point_enhancement.py
```

These reproduce small validation scans and figures used while checking the contact-resummed enhancement.

## D. Lambda_h Relic Scan

```bash
python scripts/scans/scan_relic_lambda_h_eta3.py
python scripts/figures/plot_paper_relic_lambdah_summary.py
```

This scan varies the heavy-field quartic `lambda_h` near the eta3 resonance and compares tree, standard Sommerfeld, and full contact-resummed relic abundances.

## E. Relic-Rescue Scan

Start with a pilot:

```bash
python scripts/scans/pheno_relic_rescue_scan.py --pilot --workers 4
```

Then make the best-slice paper figure:

```bash
python scripts/figures/plot_paper_relic_rescue_best.py
```

The current paper-ready best-slice figure uses

```text
M = 3 TeV,
lambda_h = 4 pi,
lambda_m = 1,
n = 3.
```

## F. Expensive Full Scans

For broad phenomenology scans:

```bash
python scripts/scans/pheno_relic_resonance_band.py --pilot --workers 4
python scripts/scans/pheno_large_lambdah_resonance_band.py --pilot --workers 4
```

Run full scans only after pilot plots look sensible. Use

```bash
--resume
--workers 4
```

or a larger worker count appropriate to the machine.

## Data and Figures

Large generated grids are ignored by default. The committed CSV files are the small or paper-critical outputs needed to regenerate the included paper figures. Other CSVs and plots can be regenerated from the scripts.

