#!/usr/bin/env python3
"""Paper-ready contour plot for the best relic-rescue slice."""

from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
VENV_DIR = REPO_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

INPUT_CSV = REPO_ROOT / "data" / "phenomenology" / "relic_rescue_scan.csv"
OUT_DIR = REPO_ROOT / "figures" / "paper"
OUT_PDF = OUT_DIR / "relic_rescue_contour_best.pdf"
OUT_PNG = OUT_DIR / "relic_rescue_contour_best.png"
OUT_V2_PDF = OUT_DIR / "relic_rescue_contour_best_v2.pdf"
OUT_V2_PNG = OUT_DIR / "relic_rescue_contour_best_v2.png"
OUT_BAND_PDF = OUT_DIR / "relic_rescue_contour_best_with_band.pdf"
POINTS_TXT = REPO_ROOT / "data" / "phenomenology" / "relic_rescue_best_points.txt"

TARGET_M = 3000.0
TARGET_LAMBDA_H = 4.0 * math.pi
TARGET_LAMBDA_M = 1.0
TARGET_N = 3
OMEGA_LOW = 0.09
OMEGA_OBS = 0.12
OMEGA_HIGH = 0.15
R_MIN = 8.0e-4
R_MAX = 2.5e-2
DELTA_MIN = -0.08
DELTA_MAX = 0.08
COLOR_ABS_LIMIT = 1.5
RHO_LABEL = r"$\rho=m_\phi/M$"


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "yes"}


def load_slice() -> list[dict[str, float | str | bool]]:
    rows: list[dict[str, float | str | bool]] = []
    with INPUT_CSV.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if not parse_bool(raw["success"]):
                continue
            M = float(raw["M"])
            lambda_h = float(raw["lambda_h"])
            lambda_m = float(raw["lambda_m"])
            n = int(float(raw["n"]))
            if (
                not math.isclose(M, TARGET_M)
                or not math.isclose(lambda_h, TARGET_LAMBDA_H)
                or not math.isclose(lambda_m, TARGET_LAMBDA_M)
                or n != TARGET_N
            ):
                continue
            row: dict[str, float | str | bool] = {}
            for key, value in raw.items():
                if key in {"standard_status", "full_status", "rescue_class", "failure"}:
                    row[key] = value
                elif key in {"alpha_lt_03", "alpha_lt_1", "gk_lt_1", "success"}:
                    row[key] = parse_bool(value)
                else:
                    row[key] = float(value) if value else math.nan
            rows.append(row)
    if not rows:
        raise RuntimeError("No successful rows found for requested best rescue slice.")
    return rows


def make_grid(rows: list[dict[str, float | str | bool]], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_values = np.array(sorted({float(row["r"]) for row in rows}))
    delta_values = np.array(sorted({float(row["delta"]) for row in rows}))
    z = np.full((delta_values.size, r_values.size), np.nan)
    # If repeated rows exist from reruns, the final occurrence wins.
    for row in rows:
        i = int(np.where(np.isclose(delta_values, float(row["delta"])))[0][0])
        j = int(np.where(np.isclose(r_values, float(row["r"])))[0][0])
        z[i, j] = float(row[key])
    return r_values, delta_values, z


def contour_if_present(ax: plt.Axes, r: np.ndarray, delta: np.ndarray, z: np.ndarray, *, levels, **kwargs):
    finite = z[np.isfinite(z)]
    if finite.size == 0:
        return None
    if np.nanmin(finite) > min(levels) or np.nanmax(finite) < max(levels):
        return None
    try:
        return ax.contour(r, delta, z, levels=levels, **kwargs)
    except Exception:
        return None


def contour_present_in_view(r: np.ndarray, delta: np.ndarray, z: np.ndarray, level: float) -> bool:
    r_mask = (r >= R_MIN) & (r <= R_MAX)
    d_mask = (delta >= DELTA_MIN) & (delta <= DELTA_MAX)
    if not np.any(r_mask) or not np.any(d_mask):
        return False
    viewed = z[np.ix_(d_mask, r_mask)]
    finite = viewed[np.isfinite(viewed)]
    return bool(finite.size and np.nanmin(finite) <= level <= np.nanmax(finite))


def boundary_delta(r_values: np.ndarray, alpha_boundary: float) -> np.ndarray:
    eta3 = math.pi**2 * TARGET_N**2 / 6.0
    return alpha_boundary / (eta3 * r_values) - 1.0


def write_points(rows: list[dict[str, float | str | bool]]) -> None:
    classes = [
        "full_rescues_underabundant_standard",
        "full_rescues_overabundant_standard",
        "standard_viable_full_underabundant",
        "standard_viable_full_overabundant",
    ]
    labels = {
        "full_rescues_underabundant_standard": "Full rescues underabundant standard",
        "full_rescues_overabundant_standard": "Full rescues overabundant standard",
        "standard_viable_full_underabundant": "Standard viable but full underabundant",
        "standard_viable_full_overabundant": "Standard viable but full overabundant",
    }
    lines = [
        "Best relic-rescue slice points\n",
        "==============================\n\n",
        "Slice: M=3000 GeV, lambda_h=4*pi, lambda_m=1.0, n=3\n",
        "Viable band: 0.09 <= Omega h^2 <= 0.15\n\n",
    ]
    for rescue_class in classes:
        selected = [row for row in rows if row["rescue_class"] == rescue_class]
        selected = sorted(selected, key=lambda row: (float(row["r"]), float(row["delta"])))
        lines.append(f"{labels[rescue_class]} ({len(selected)} points)\n")
        if not selected:
            lines.append("  none\n\n")
            continue
        lines.append(
            "  r              delta        eta/eta3     alpha        gk           "
            "Omega_standard  Omega_full     Omega_full/Omega_standard\n"
        )
        for row in selected:
            lines.append(
                f"  {float(row['r']):.8e}  {float(row['delta']):+.6f}  "
                f"{float(row['eta_over_eta_n']):.6f}  {float(row['alpha']):.8e}  "
                f"{float(row['gk']):.8e}  {float(row['omega_standard']):.8e}  "
                f"{float(row['omega_full']):.8e}  {float(row['ratio_full_standard']):.8e}\n"
            )
        lines.append("\n")
    POINTS_TXT.parent.mkdir(parents=True, exist_ok=True)
    POINTS_TXT.write_text("".join(lines), encoding="utf-8")


def make_plot(rows: list[dict[str, float | str | bool]], *, output_pdf: Path, output_png: Path | None, with_band: bool) -> dict[str, object]:
    r, delta, log_ratio = make_grid(rows, "log10_ratio_full_standard")
    _, _, omega_full = make_grid(rows, "omega_full")
    _, _, omega_standard = make_grid(rows, "omega_standard")
    r_mask = (r >= R_MIN) & (r <= R_MAX)
    delta_mask = (delta >= DELTA_MIN) & (delta <= DELTA_MAX)
    displayed = log_ratio[np.ix_(delta_mask, r_mask)]
    displayed_finite = displayed[np.isfinite(displayed)]
    if displayed_finite.size == 0:
        raise RuntimeError("No finite values in requested display region.")
    displayed_min = float(np.nanmin(displayed_finite))
    displayed_max = float(np.nanmax(displayed_finite))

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
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.7, 4.8), constrained_layout=True)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#e8e8e8")
    masked_ratio = np.ma.masked_invalid(log_ratio)
    mesh = ax.pcolormesh(
        r,
        delta,
        masked_ratio,
        shading="auto",
        cmap=cmap,
        norm=TwoSlopeNorm(vcenter=0.0, vmin=-COLOR_ABS_LIMIT, vmax=COLOR_ABS_LIMIT),
        rasterized=True,
    )

    if with_band:
        contour_if_present(ax, r, delta, omega_full, levels=[OMEGA_LOW, OMEGA_HIGH], colors="black", linewidths=0.8, alpha=0.62)
        contour_if_present(ax, r, delta, omega_standard, levels=[OMEGA_LOW, OMEGA_HIGH], colors="0.35", linestyles="--", linewidths=0.8, alpha=0.72)
    full_contour = contour_if_present(ax, r, delta, omega_full, levels=[OMEGA_OBS], colors="black", linewidths=2.2)
    standard_contour = contour_if_present(ax, r, delta, omega_standard, levels=[OMEGA_OBS], colors="0.25", linestyles="--", linewidths=2.2)

    dense_r = np.logspace(np.log10(R_MIN), np.log10(R_MAX), 500)
    gk_delta = boundary_delta(dense_r, 1.0 / (4.0 * math.pi))
    gk_mask = (gk_delta >= DELTA_MIN) & (gk_delta <= DELTA_MAX)
    gk_present = bool(np.any(gk_mask))
    if gk_present:
        ax.plot(dense_r[gk_mask], gk_delta[gk_mask], color="#6A3D9A", linestyle="-.", linewidth=1.8)

    alpha1_delta = boundary_delta(dense_r, 1.0)
    alpha1_mask = (alpha1_delta >= DELTA_MIN) & (alpha1_delta <= DELTA_MAX)
    if np.any(alpha1_mask):
        ax.plot(dense_r[alpha1_mask], alpha1_delta[alpha1_mask], color="#E69F00", linestyle=":", linewidth=1.5)

    ax.set_xscale("log")
    ax.set_xlim(R_MIN, R_MAX)
    ax.set_ylim(DELTA_MIN, DELTA_MAX)
    ax.set_xlabel(RHO_LABEL)
    ax.set_ylabel(r"$\delta=\eta/\eta_3-1$")
    ax.grid(True, which="major", color="0.65", linewidth=0.7, alpha=0.25)
    ax.grid(False, which="minor")

    ax.text(
        0.035,
        0.955,
        r"$M=3\,{\rm TeV},\ \lambda_h=4\pi,\ \lambda_m=1,\ n=3$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.8,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 2.5},
    )

    handles = [
        Line2D([0], [0], color="black", lw=2.2, label=r"$\Omega_{\rm full}h^2=0.12$"),
        Line2D([0], [0], color="0.25", lw=2.2, ls="--", label=r"$\Omega_{\rm standard}h^2=0.12$"),
    ]
    if gk_present:
        handles.append(Line2D([0], [0], color="#6A3D9A", lw=1.8, ls="-.", label=r"$g_\kappa=1$"))
    ax.legend(handles=handles, frameon=True, framealpha=0.9, edgecolor="0.84", loc="lower left", handlelength=2.25)

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.ax.tick_params(labelsize=10)
    cbar.set_label(r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")

    fig.savefig(output_pdf, bbox_inches="tight")
    if output_png is not None:
        fig.savefig(output_png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return {
        "displayed_min": displayed_min,
        "displayed_max": displayed_max,
        "full_contour_present": full_contour is not None and contour_present_in_view(r, delta, omega_full, OMEGA_OBS),
        "standard_contour_present": standard_contour is not None and contour_present_in_view(r, delta, omega_standard, OMEGA_OBS),
        "gk_present": gk_present,
    }


def main() -> None:
    rows = load_slice()
    make_plot(rows, output_pdf=OUT_PDF, output_png=OUT_PNG, with_band=True)
    stats = make_plot(rows, output_pdf=OUT_V2_PDF, output_png=OUT_V2_PNG, with_band=False)
    make_plot(rows, output_pdf=OUT_BAND_PDF, output_png=None, with_band=True)
    write_points(rows)
    max_row = max(rows, key=lambda row: float(row["ratio_full_standard"]))
    min_row = min(rows, key=lambda row: float(row["ratio_full_standard"]))
    print(f"wrote {OUT_PDF}")
    print(f"wrote {OUT_PNG}")
    print(f"wrote {OUT_V2_PDF}")
    print(f"wrote {OUT_V2_PNG}")
    print(f"wrote {OUT_BAND_PDF}")
    print(f"wrote {POINTS_TXT}")
    print(f"r-range used = [{R_MIN:.3e}, {R_MAX:.3e}]")
    print(
        "displayed log10(Omega_full/Omega_standard) range = "
        f"[{stats['displayed_min']:.6g}, {stats['displayed_max']:.6g}]"
    )
    print(f"full 0.12 contour present = {stats['full_contour_present']}")
    print(f"standard 0.12 contour present = {stats['standard_contour_present']}")
    print(
        "max ratio = "
        f"{float(max_row['ratio_full_standard']):.8e} at r={float(max_row['r']):.8e}, "
        f"delta={float(max_row['delta']):+.6f}, omega_full={float(max_row['omega_full']):.8e}"
    )
    print(
        "min ratio = "
        f"{float(min_row['ratio_full_standard']):.8e} at r={float(min_row['r']):.8e}, "
        f"delta={float(min_row['delta']):+.6f}, omega_full={float(min_row['omega_full']):.8e}"
    )
    for rescue_class in [
        "full_rescues_underabundant_standard",
        "full_rescues_overabundant_standard",
        "standard_viable_full_underabundant",
        "standard_viable_full_overabundant",
    ]:
        count = sum(row["rescue_class"] == rescue_class for row in rows)
        print(f"{rescue_class}: {count}")


if __name__ == "__main__":
    main()
