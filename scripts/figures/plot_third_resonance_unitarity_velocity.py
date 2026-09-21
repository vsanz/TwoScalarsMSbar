#!/usr/bin/env python3
"""Plot the third-resonance velocity dependence against the s-wave unitarity ceiling."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
VENV_DIR = REPO_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "scans"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scan_pheno_alpha_reu_imu_1d import build_validated_eta3_benchmark
from simp.contact_elastic import (
    annihilation_unitarity_bound_identical,
    s_matrix_contact_resummed,
    sigma_annihilation_vrel_from_smatrix,
)
from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement

BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "pheno_1d_scan"
DEFAULT_PAPER_DIR = REPO_ROOT / "figures" / "paper"
CSV_PATH = DEFAULT_OUTPUT_DIR / "third_resonance_unitarity_velocity.csv"
SUMMARY_PATH = DEFAULT_OUTPUT_DIR / "third_resonance_unitarity_velocity_summary.txt"
CAPTION_PATH = DEFAULT_OUTPUT_DIR / "third_resonance_unitarity_velocity_caption.txt"
PDF_PATH = DEFAULT_PAPER_DIR / "third_resonance_unitarity_velocity.pdf"
PNG_PATH = DEFAULT_PAPER_DIR / "third_resonance_unitarity_velocity.png"

BASE_COUNT = 320
CROSSING_REFINE_COUNT = 120
LOCAL_REFINE_COUNT = 80
S0_TOLERANCE = 1.0e-8
SOLVER_KWARGS = {"x_max": 20.0, "rtol": 1.0e-9, "atol": 1.0e-11}
VALIDATION_SAMPLES = 28


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-yaml", type=Path, default=BENCHMARK_YAML)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--v-min", type=float, default=1.0e-6)
    parser.add_argument("--v-max", type=float, default=0.3)
    return parser.parse_args()


def load_simple_yaml(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split(":", 1)
        text = value.strip()
        if text in {"true", "false"}:
            parsed: Any = text == "true"
        else:
            try:
                parsed = ast.literal_eval(text)
            except Exception:
                parsed = text
        data[key.strip()] = parsed
    return data


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.linewidth": 0.9,
            "lines.linewidth": 2.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def build_peak_params(metadata: dict[str, Any]) -> ModelParams:
    benchmark = build_validated_eta3_benchmark()
    mass = float(metadata["M"])
    alpha_peak = float(metadata["alpha_peak"])
    return ModelParams(
        M=mass,
        mphi=float(metadata["mphi"]),
        kappa=mass * math.sqrt(4.0 * math.pi * alpha_peak),
        lambda_h=benchmark.params.lambda_h,
        lambda_m=benchmark.params.lambda_m,
        lambda_3=benchmark.params.lambda_3,
        mu=float(metadata["mu"]),
    )


def benchmark_contact(metadata: dict[str, Any]) -> complex:
    return complex(float(metadata["Re_u"]), float(metadata["Im_u"]))


def logspace_with_refinement(v_min: float, v_max: float, extra: list[np.ndarray] | None = None) -> np.ndarray:
    pieces = [np.logspace(math.log10(v_min), math.log10(v_max), BASE_COUNT)]
    if extra:
        pieces.extend(extra)
    return np.unique(np.concatenate(pieces))


def finite_crossing_intervals(v: np.ndarray, values: np.ndarray, level: float = 1.0) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    finite = np.isfinite(values)
    for x0, x1, y0, y1, ok0, ok1 in zip(v[:-1], v[1:], values[:-1], values[1:], finite[:-1], finite[1:]):
        if not (ok0 and ok1):
            continue
        if (y0 - level) == 0.0 or (y1 - level) == 0.0 or (y0 - level) * (y1 - level) < 0.0:
            intervals.append((float(x0), float(x1)))
    return intervals


def evaluate_grid(
    params: ModelParams,
    u_override: complex,
    velocities: np.ndarray,
) -> tuple[list[dict[str, float | str]], list[tuple[float, str]]]:
    rows: list[dict[str, float | str]] = []
    failures: list[tuple[float, str]] = []
    sigma_tree = -4.0 * float(u_override.imag)

    for velocity in velocities:
        v = float(velocity)
        try:
            enhancement = full_enhancement(params, v, u_override=u_override, **SOLVER_KWARGS)
            sigma_v_full_existing = sigma_tree * enhancement.S_full
            sigma_v_standard = sigma_tree * enhancement.S_standard
            sigma_v_unit = params.vrel_from_v(v) * annihilation_unitarity_bound_identical(params, v)
            s_unit_numeric = sigma_v_unit / sigma_tree
            s_unit_formula = math.pi / (params.M**2 * v * (-float(u_override.imag)))
            rows.append(
                {
                    "v": v,
                    "v_rel": float(params.vrel_from_v(v)),
                    "S_standard": float(enhancement.S_standard),
                    "S_full": float(enhancement.S_full),
                    "S_unit_numeric": float(s_unit_numeric),
                    "S_unit_formula": float(s_unit_formula),
                    "sigma_v_tree_GeV_minus2": float(sigma_tree),
                    "sigma_v_standard_GeV_minus2": float(sigma_v_standard),
                    "sigma_v_full_from_existing_GeV_minus2": float(sigma_v_full_existing),
                    "sigma_v_unit_GeV_minus2": float(sigma_v_unit),
                    "R_unit_standard": float(sigma_v_standard / sigma_v_unit),
                    "R_unit_full": float(sigma_v_full_existing / sigma_v_unit),
                    "sigma_v_full_from_smatrix_GeV_minus2": math.nan,
                    "rate_reconstruction_rel_diff": math.nan,
                    "s_unit_formula_rel_diff": float(abs(s_unit_formula / s_unit_numeric - 1.0)),
                    "abs_S0_full": math.nan,
                    "status": "ok",
                }
            )
        except Exception as exc:
            failures.append((v, str(exc)))

    rows.sort(key=lambda row: float(row["v"]))
    return rows, failures


def refine_velocity_grid(
    params: ModelParams,
    u_override: complex,
    v_min: float,
    v_max: float,
) -> tuple[list[dict[str, float | str]], list[tuple[float, str]]]:
    base_grid = logspace_with_refinement(v_min, v_max)
    base_rows, failures = evaluate_grid(params, u_override, base_grid)
    if not base_rows:
        raise RuntimeError("No successful velocity points were evaluated")

    v = np.asarray([float(row["v"]) for row in base_rows], dtype=float)
    naive = np.asarray([float(row["R_unit_standard"]) for row in base_rows], dtype=float)
    full = np.asarray([float(row["R_unit_full"]) for row in base_rows], dtype=float)

    extra: list[np.ndarray] = []
    for left, right in finite_crossing_intervals(v, naive, level=1.0):
        extra.append(np.logspace(math.log10(left), math.log10(right), CROSSING_REFINE_COUNT))

    peak_index = int(np.nanargmax(full))
    if 0 < peak_index < len(v) - 1:
        extra.append(np.logspace(math.log10(v[peak_index - 1]), math.log10(v[peak_index + 1]), LOCAL_REFINE_COUNT))

    sharpness = np.abs(np.diff(np.log10(np.asarray([float(row["S_full"]) for row in base_rows], dtype=float))) / np.diff(np.log10(v)))
    for idx in np.where(sharpness > 0.6)[0]:
        extra.append(np.logspace(math.log10(v[idx]), math.log10(v[idx + 1]), LOCAL_REFINE_COUNT))

    final_grid = logspace_with_refinement(v_min, v_max, extra)
    return evaluate_grid(params, u_override, final_grid)


def write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def crossing_summary(v: np.ndarray, ratio: np.ndarray) -> str:
    crossings = finite_crossing_intervals(v, ratio, level=1.0)
    if not crossings:
        return "none"
    return ", ".join(f"[{left:.6e}, {right:.6e}]" for left, right in crossings)


def validation_velocity_subset(rows: list[dict[str, float | str]]) -> np.ndarray:
    count = min(len(rows), VALIDATION_SAMPLES)
    indices = np.unique(np.linspace(0, len(rows) - 1, count, dtype=int))
    ratio = np.asarray([float(row["R_unit_full"]) for row in rows], dtype=float)
    naive = np.asarray([float(row["R_unit_standard"]) for row in rows], dtype=float)
    v = np.asarray([float(row["v"]) for row in rows], dtype=float)
    special = {int(np.nanargmax(ratio)), int(np.nanargmax(naive))}
    for left, right in finite_crossing_intervals(v, naive, level=1.0):
        left_idx = int(np.argmin(np.abs(v - left)))
        right_idx = int(np.argmin(np.abs(v - right)))
        special.update({left_idx, right_idx})
    indices = np.unique(np.concatenate([indices, np.fromiter(sorted(special), dtype=int)]))
    return np.asarray([float(rows[index]["v"]) for index in indices], dtype=float)


def apply_smatrix_validation(
    rows: list[dict[str, float | str]],
    params: ModelParams,
    u_override: complex,
) -> tuple[float, float]:
    by_velocity = {float(row["v"]): row for row in rows}
    worst_rate_diff = 0.0
    worst_abs_s0 = 0.0
    for velocity in validation_velocity_subset(rows):
        matrices = s_matrix_contact_resummed(params, float(velocity), u_override=u_override, **SOLVER_KWARGS)
        sigma_smatrix = sigma_annihilation_vrel_from_smatrix(matrices.S0_full, params, float(velocity))
        row = by_velocity[float(velocity)]
        sigma_existing = float(row["sigma_v_full_from_existing_GeV_minus2"])
        rel_diff = abs(sigma_smatrix / sigma_existing - 1.0)
        row["sigma_v_full_from_smatrix_GeV_minus2"] = float(sigma_smatrix)
        row["rate_reconstruction_rel_diff"] = float(rel_diff)
        row["abs_S0_full"] = float(abs(matrices.S0_full))
        worst_rate_diff = max(worst_rate_diff, float(rel_diff))
        worst_abs_s0 = max(worst_abs_s0, float(abs(matrices.S0_full)))
    return worst_rate_diff, worst_abs_s0


def proposed_caption(metadata: dict[str, Any], params: ModelParams, u_override: complex) -> str:
    return (
        "Velocity dependence of the s-wave Sommerfeld enhancement at the numerical third Yukawa resonance. "
        "The long-range result "
        r"$S(v)$ is compared with the contact-resummed factor "
        r"$S_{\rm full}(v)=S(v)/|1+uG_{\rm MS}|^2$. "
        "The dashed line denotes the partial-wave unitarity ceiling expressed as an effective enhancement "
        "relative to the matched tree-level annihilation rate. "
        "The ordinary factorised prescription exceeds this ceiling at sufficiently small velocity, whereas the "
        "contact-resummed result remains unitary. "
        rf"We use $v=p/M$, $v_{{\rm rel}}=2v$, the identical-scalar normalization of Eq. (4.45), "
        rf"$M={params.M:.0f}\,\mathrm{{GeV}}$, $m_\phi={params.mphi:.0f}\,\mathrm{{GeV}}$, "
        rf"$\alpha_{{\rm peak}}={float(metadata['alpha_peak']):.12f}$, "
        rf"$\mathrm{{Re}}\,u={u_override.real:.12e}\,\mathrm{{GeV}}^{{-2}}$, and "
        rf"$\mathrm{{Im}}\,u={u_override.imag:.12e}\,\mathrm{{GeV}}^{{-2}}$. "
        r"Here $\alpha_{\rm peak}$ is the numerically determined maximum of the ordinary Yukawa Sommerfeld factor "
        r"at $v=10^{-4}$."
    )


def plot_rows(
    rows: list[dict[str, float | str]],
    *,
    metadata: dict[str, Any],
    params: ModelParams,
    u_override: complex,
    pdf_path: Path,
    png_path: Path,
) -> None:
    configure_matplotlib()
    v = np.asarray([float(row["v"]) for row in rows], dtype=float)
    s_standard = np.asarray([float(row["S_standard"]) for row in rows], dtype=float)
    s_full = np.asarray([float(row["S_full"]) for row in rows], dtype=float)
    s_unit = np.asarray([float(row["S_unit_numeric"]) for row in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(7.6, 4.9), constrained_layout=True)
    ax.loglog(v, s_standard, color="#1b9e77", label="Long-range only")
    ax.loglog(v, s_full, color="#d95f02", label="Contact-resummed")
    ax.loglog(v, s_unit, color="black", linestyle="--", linewidth=1.6, label=r"$s$-wave unitarity ceiling")
    ax.set_xlabel(r"$v=p/M$")
    ax.set_ylabel(r"effective enhancement")
    ax.grid(True, which="both", linestyle=":", alpha=0.28)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.93, edgecolor="0.82")

    annotation = "\n".join(
        [
            rf"$M={params.M:.0f}\,\mathrm{{GeV}}$",
            rf"$m_\phi={params.mphi:.0f}\,\mathrm{{GeV}}$",
            rf"$\alpha_{{\rm peak}}={float(metadata['alpha_peak']):.6f}$",
            rf"$\widehat u_{{\rm re}}={-params.M**2 * 0.0 + params.M**2 * u_override.real:.6f}$",
            rf"$\widehat u_{{\rm im}}={params.M**2 * (-u_override.imag):.6f}$",
        ]
    )
    ax.text(
        0.98,
        0.98,
        annotation,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox={"facecolor": "white", "edgecolor": "0.82", "alpha": 0.95, "pad": 3.0},
    )

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    metadata = load_simple_yaml(args.benchmark_yaml)
    params = build_peak_params(metadata)
    u_override = benchmark_contact(metadata)
    rows, failures = refine_velocity_grid(params, u_override, float(args.v_min), float(args.v_max))
    if not rows:
        raise RuntimeError("Velocity scan produced no successful rows")
    worst_rate_diff, worst_abs_s0 = apply_smatrix_validation(rows, params, u_override)

    sigma_tree = -4.0 * float(u_override.imag)
    v = np.asarray([float(row["v"]) for row in rows], dtype=float)
    r_unit_full = np.asarray([float(row["R_unit_full"]) for row in rows], dtype=float)
    r_unit_standard = np.asarray([float(row["R_unit_standard"]) for row in rows], dtype=float)
    rate_diff = np.asarray([float(row["rate_reconstruction_rel_diff"]) for row in rows], dtype=float)
    s_unit_diff = np.asarray([float(row["s_unit_formula_rel_diff"]) for row in rows], dtype=float)

    max_idx = int(np.nanargmax(r_unit_full))
    max_r_unit = float(r_unit_full[max_idx])
    max_r_unit_v = float(v[max_idx])
    if max_r_unit > 1.0 + S0_TOLERANCE:
        raise RuntimeError(
            f"Contact-resummed annihilation exceeds the unitarity ceiling: R_unit,max={max_r_unit:.12e} at v={max_r_unit_v:.12e}"
        )

    caption = proposed_caption(metadata, params, u_override)

    csv_path = args.output_dir / CSV_PATH.name
    summary_path = args.output_dir / SUMMARY_PATH.name
    caption_path = args.output_dir / CAPTION_PATH.name
    pdf_path = args.paper_dir / PDF_PATH.name
    png_path = args.paper_dir / PNG_PATH.name
    write_csv(csv_path, rows)
    caption_path.write_text(caption + "\n", encoding="utf-8")
    plot_rows(rows, metadata=metadata, params=params, u_override=u_override, pdf_path=pdf_path, png_path=png_path)

    figure4_note = (
        "No explicit Figure 4 source mapping was found in the repository metadata. "
        "The closest existing manuscript-style velocity figure is generated by "
        "scripts/scans/universal_resonance_contact_scan.py -> figures/paper/universal_resonance_contact_velocity.pdf.\n"
    )
    summary = "".join(
        [
            "Third-resonance unitarity velocity figure summary\n",
            "===============================================\n\n",
            "Figure/source inspection\n",
            "------------------------\n",
            figure4_note,
            "Figure 5 source mapping recorded in data/checks/factor4_update_summary.txt:\n",
            "  scripts/checks/check_mini_grid_factorisation_lowv.py\n\n",
            "Reused numerical implementations\n",
            "--------------------------------\n",
            "S(v): simp.sommerfeld.full_enhancement / solve_sommerfeld_yukawa\n",
            "G_MSbar(0;E): simp.sommerfeld.G_MSbar_zero_E (used internally by existing functions)\n",
            "u(mu): simp.sommerfeld.contact_coupling_u_msbar for benchmark definition, with saved benchmark override from outputs/pheno_1d_scan/benchmark.yaml\n",
            "S_full(v): simp.sommerfeld.full_enhancement\n",
            "S-matrix cross-check: simp.contact_elastic.s_matrix_contact_resummed and sigma_annihilation_vrel_from_smatrix\n\n",
            "Benchmark used\n",
            "--------------\n",
            f"M = {params.M:.12f} GeV\n",
            f"mphi = {params.mphi:.12f} GeV\n",
            f"rho = {params.r:.12f}\n",
            f"mu = {params.mu:.12f} GeV\n",
            f"alpha_peak = {float(metadata['alpha_peak']):.16e}\n",
            f"alpha_peak was determined numerically from S(v=1e-4)\n",
            f"Re_u benchmark = {u_override.real:.16e} GeV^-2\n",
            f"Im_u benchmark = {u_override.imag:.16e} GeV^-2\n",
            f"uhat_re benchmark = {params.M**2 * u_override.real:.16e}\n",
            f"uhat_im benchmark = {params.M**2 * (-u_override.imag):.16e}\n",
            f"sigma_ann v_rel tree = -4 Im_u = {sigma_tree:.16e} GeV^-2\n\n",
            "Validation\n",
            "----------\n",
            f"velocity range used = [{float(v[0]):.8e}, {float(v[-1]):.8e}]\n",
            f"successful points = {len(rows)}\n",
            f"failed points = {len(failures)}\n",
            f"max R_unit(full) = {max_r_unit:.16e} at v = {max_r_unit_v:.16e}\n",
            f"max R_unit(naive factorised) = {float(np.nanmax(r_unit_standard)):.16e} at v = {float(v[int(np.nanargmax(r_unit_standard))]):.16e}\n",
            f"naive factorised crossing intervals = {crossing_summary(v, r_unit_standard)}\n",
            f"validated S-matrix sample size = {int(np.sum(np.isfinite(rate_diff)))}\n",
            f"max |sigma_v(full from S0) / sigma_v(full existing) - 1| = {float(np.nanmax(rate_diff)):.16e}\n",
            f"max |S_unit(formula) / S_unit(numeric) - 1| = {float(np.nanmax(s_unit_diff)):.16e}\n",
            f"max |S0_full| on validation subset = {worst_abs_s0:.16e}\n",
            f"unitarity tolerance = {S0_TOLERANCE:.1e}\n",
            (
                "resummed result stays below the ceiling within the stated tolerance\n"
                if max_r_unit <= 1.0 + S0_TOLERANCE
                else "resummed result exceeds the ceiling\n"
            ),
            "\n",
            "Outputs\n",
            "-------\n",
            f"CSV = {csv_path}\n",
            f"Summary = {summary_path}\n",
            f"Caption = {caption_path}\n",
            f"PDF = {pdf_path}\n",
            f"PNG = {png_path}\n",
        ]
    )
    summary_path.write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
