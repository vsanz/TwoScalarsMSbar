# TwoScalarsMSbar

Numerical research code for a two-scalar light-mediator dark-matter model with a renormalised non-relativistic MSbar treatment of the zero-distance Green's function, Sommerfeld enhancement, contact-resummed annihilation, and Boltzmann relic abundance.

This repository accompanies the paper:

**Phenomenology of Light-Mediator Scalar Dark Matter from a Renormalised Non-Relativistic Framework**

## Physics Ingredients

The code implements a model with two real scalars, a heavy dark matter field `chi` and a lighter mediator `phi`. The main numerical ingredients are:

- attractive Yukawa potential from light-mediator exchange,
- zero-distance Green's function in the MSbar scheme,
- standard Sommerfeld enhancement `S(v)`,
- contact-resummed enhancement `S_full(v)`,
- full Boltzmann relic abundance calculation without the fixed `x_f ~ 20` approximation,
- relic-rescue phenomenology near Sommerfeld resonance bands.

The velocity convention is

```text
v = p / M,    v_rel = 2 v,    E = M v^2,    x = M / T.
```

## Installation

```bash
git clone <repo-url>
cd TwoScalarsMSbar
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
pip install -r requirements.txt
```

## Tests

```bash
pytest -q
```

The tests cover tree-level annihilation, convention checks, Sommerfeld sanity limits, contact-resummed enhancement consistency, Boltzmann thermal averaging, relic-abundance scaling, and the optional self-interaction solver.

## Reproducing Results

The scripts are grouped by purpose:

- `scripts/checks/`: benchmark and validation checks,
- `scripts/scans/`: numerical scans,
- `scripts/figures/`: paper-style plotting from saved CSV outputs.

Suggested staged workflow:

```bash
pytest -q
python scripts/checks/check_mathematica_benchmark.py
python scripts/checks/check_boltzmann_eta3_point.py
python scripts/scans/scan_relic_lambda_h_eta3.py
python scripts/scans/pheno_relic_rescue_scan.py --pilot --workers 4
python scripts/figures/plot_paper_relic_lambdah_summary.py
python scripts/figures/plot_paper_relic_rescue_best.py
```

Full scans can be CPU-intensive. Use `--pilot` first, use `--resume` when available, and use `--workers N` on a local workstation for independent scan points.

The large-`lambda_h = 4 pi` benchmark is a perturbative-boundary benchmark, not a deeply weak-coupling point.

## Data Policy

Generated CSV files and figures can be regenerated from the scripts. Large generated grids are ignored by default and should not be committed unless explicitly needed for a paper figure or benchmark. Small benchmark data and final paper figures are kept in the repository for reproducibility.

## Citation

If you use this code, please cite the associated paper. Placeholder arXiv information will be updated when available.

