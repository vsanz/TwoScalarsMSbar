# TwoScalarsMSbar

Research code for a two-scalar dark-matter model with a light mediator, written around a renormalised non-relativistic `MSbar` treatment of the zero-distance Green's function, Sommerfeld enhancement, contact-resummed annihilation, relic-density evolution, and elastic self-interactions.

This repository accompanies the project:

`Phenomenology of Light-Mediator Scalar Dark Matter from a Renormalised Non-Relativistic Framework`

## What This Repository Does

The code studies a model with two real scalars:

- `chi`: the heavy dark-matter field,
- `phi`: the lighter mediator.

The main numerical ingredients implemented in the package are:

- Yukawa-potential Sommerfeld enhancement,
- the renormalised zero-distance Green's function in the `MSbar` scheme,
- standard long-range enhancement `S(v)`,
- contact-resummed enhancement `S_full(v)`,
- thermal averaging and Boltzmann evolution for relic abundance,
- model-level and universal near-resonance scans,
- elastic `s`-wave self-interaction observables, including contact-resummed variants.

The non-relativistic convention used throughout is

```text
v = p / M,    v_rel = 2 v,    E = M v^2,    x = M / T.
```

## Repository Layout

The project is organised so that the reusable physics lives in `src/`, reproducible workflows live in `scripts/`, and generated artefacts are saved in `data/`, `outputs/`, and `figures/`.

- `src/simp/`
  Physics modules for Sommerfeld factors, contact matching, Boltzmann evolution, thermal averages, relic density, universal variables, and elastic self-interactions.
- `scripts/checks/`
  One-point and small-grid validations used to test conventions and numerical stability.
- `scripts/scans/`
  Production and pilot scans for resonance diagnostics, relic contours, model-level observables, and self-interaction studies.
- `scripts/figures/`
  Plotting scripts that turn saved CSV outputs into paper-style figures.
- `tests/`
  Pytest coverage for matching conventions, Sommerfeld behaviour, contact elastic observables, and relic-related helpers.
- `docs/`
  Short notes on numerical conventions and reproduction workflow.
- `data/`
  Committed benchmark tables and paper-relevant intermediate products.
- `outputs/`
  Generated scan products and derived CSV/PDF/PNG outputs.
- `figures/`
  Final and diagnostic figures, including paper-facing assets.

## Installation

The repository is set up as a standard editable Python package.

```bash
git clone <repo-url>
cd TwoScalarsMSbar
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
pip install -r requirements.txt
```

Requirements:

- Python `>= 3.10`
- `numpy`
- `scipy`
- `matplotlib`
- `pandas`
- `tqdm`
- `pytest` for the test suite

## Quick Start

Run the test suite first:

```bash
pytest -q
```

Then run a couple of benchmark checks:

```bash
python scripts/checks/check_mathematica_benchmark.py
python scripts/checks/check_boltzmann_eta3_point.py
```

These validate the main matching conventions and the reference Boltzmann setup used elsewhere in the repository.

## Main Workflows

There are a lot of scripts in the tree, but most recent work in the repository falls into four practical groups.

### 1. Pedagogical and Resonance Diagnostics

Use these when you want clean long-range Yukawa resonance plots or the refined third-resonance benchmark selection:

```bash
python scripts/scans/scan_pheno_alpha_reu_imu_1d.py
python scripts/figures/plot_pheno_alpha_reu_imu_1d.py
python scripts/figures/plot_sommerfeld_resonances_vs_eta.py
```

Relevant outputs are committed under:

- `outputs/pheno_1d_scan/`
- `outputs/pedagogical_resonances/`

### 2. Relic-Density Scans and Viability Contours

These scripts compare standard Sommerfeld treatment against the contact-resummed one, both in universal variables and in model parameters:

```bash
python scripts/scans/scan_relic_contact_1d.py
python scripts/scans/scan_relic_target_contours.py
python scripts/scans/scan_model_uhat_im_target_ratio.py
python scripts/scans/scan_model_relic_contours_near_resonance.py
```

Plotting helpers live in:

- `scripts/figures/plot_relic_contact_1d.py`
- `scripts/figures/plot_relic_target_contours.py`
- `scripts/figures/plot_model_relic_contours_near_resonance.py`

Committed outputs live under:

- `outputs/relic_1d/`
- `outputs/relic_contours/`
- `outputs/model_resonance/`
- `figures/paper/`

### 3. Self-Interaction Studies

The repository now includes contact-resummed elastic `s`-wave observables and several scans around the third numerical resonance:

```bash
python scripts/checks/check_contact_elastic_smatrix.py
python scripts/scans/scan_self_interaction_benchmarks.py
python scripts/scans/scan_self_interaction_ratio_vs_mass_hierarchy.py
python scripts/scans/scan_self_interaction_absolute_vs_M.py
```

Plotting helpers:

```bash
python scripts/figures/plot_self_interaction_ratio_vs_mass_hierarchy.py
python scripts/figures/plot_self_interaction_absolute_vs_M.py
```

Outputs are committed under:

- `outputs/self_interactions/`
- `figures/self_interaction_*`

### 4. Older Broad Phenomenology and Paper Workflows

The repository still keeps the broader scan scripts used earlier in the project, for example:

```bash
python scripts/scans/scan_relic_lambda_h_eta3.py
python scripts/scans/pheno_relic_rescue_scan.py --pilot --workers 4
python scripts/scans/universal_resonance_contact_scan.py
```

These feed the paper-style summary figures in `figures/paper/`.

## Reproducibility Notes

- Start with `--pilot` variants when available.
- Some scans accept `--workers N`; these can be CPU-intensive.
- Several figure scripts expect the corresponding CSV outputs to already exist.
- The repository intentionally commits a mix of source code and selected generated outputs so that paper figures can be reproduced without rerunning every expensive scan from scratch.

For a more step-by-step workflow, see [docs/reproduction.md](docs/reproduction.md).  
For conventions and numerical formulas, see [docs/numerical_method.md](docs/numerical_method.md).

## Current Physics Scope

At the time of this README update, the repository includes:

- benchmark and mini-grid checks for contact matching conventions,
- refined third-resonance diagnostics based on numerical Yukawa peaks,
- relic-target contour scans in both universal and model variables,
- publication-style paper figures for the resonance and relic analyses,
- elastic self-interaction scans as functions of mass hierarchy and absolute heavy mass.

This is a research repository, so some directories contain overlapping generations of scripts that reflect the evolution of the analysis. The most reliable way to orient yourself is usually:

1. start from `src/simp/` for the physics implementation,
2. inspect `scripts/checks/` for validated benchmarks,
3. inspect `scripts/scans/` for the production workflow you care about,
4. inspect `outputs/` and `figures/` for committed results.

## Testing

Run:

```bash
pytest -q
```

The tests cover, among other things:

- contact-matching conventions,
- Sommerfeld limits and resonance behaviour,
- contact-resummed elastic observables,
- relic-density helper logic.

## Citation

If you use this repository in academic work, please cite the associated paper and this codebase. The repository already includes [CITATION.cff](CITATION.cff).

## License

This project is released under the MIT license. See [LICENSE](LICENSE).
