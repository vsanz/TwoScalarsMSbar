#!/usr/bin/env python3
"""Phenomenology 1D scans with a cheap resonance diagnostic first."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
VENV_DIR = REPO_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from simp.parameters import ModelParams
from simp.sommerfeld import contact_coupling_u_msbar, solve_sommerfeld_yukawa

DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "pheno_1d_scan"
ETA_RESONANCES = tuple(math.pi**2 * n**2 / 6.0 for n in range(1, 4))
ETA3 = ETA_RESONANCES[2]
DIAGNOSTIC_V = 1.0e-4


@dataclass(frozen=True)
class Benchmark:
    name: str
    description: str
    params: ModelParams

    @property
    def u_msbar(self) -> complex:
        return contact_coupling_u_msbar(self.params)

    @property
    def uhat_re(self) -> float:
        return self.params.M**2 * self.u_msbar.real

    @property
    def uhat_im(self) -> float:
        return self.params.M**2 * (-self.u_msbar.imag)


@dataclass(frozen=True)
class ResonanceBand:
    n: int
    alpha_hulthen: float
    alpha_peak: float
    alpha_left: float
    alpha_right: float
    S_peak: float


@dataclass(frozen=True)
class ThirdResonanceSelection:
    alpha_left: float
    alpha_peak: float
    alpha_right: float
    S_peak: float
    criterion_label: str
    criterion_fraction: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--mode",
        choices=("diagnostic", "full"),
        default="diagnostic",
        help="Run only the cheap resonance diagnostic, or continue to the expensive full scans.",
    )
    return parser.parse_args()


def build_validated_eta3_benchmark() -> Benchmark:
    mass = 1000.0
    mphi = 10.0
    mu = mass
    alpha = ETA3 * mphi / mass
    kappa = mass * math.sqrt(4.0 * math.pi * alpha)
    params = ModelParams(
        M=mass,
        mphi=mphi,
        kappa=kappa,
        lambda_h=0.1,
        lambda_m=1.0,
        lambda_3=0.0,
        mu=mu,
    )
    return Benchmark(
        name="validated_eta3_benchmark",
        description="Repository eta_3 benchmark from scripts/checks/check_boltzmann_eta3_point.py",
        params=params,
    )


def params_with_alpha(benchmark: Benchmark, alpha: float) -> ModelParams:
    mass = benchmark.params.M
    return ModelParams(
        M=mass,
        mphi=benchmark.params.mphi,
        kappa=mass * math.sqrt(4.0 * math.pi * alpha),
        lambda_h=benchmark.params.lambda_h,
        lambda_m=benchmark.params.lambda_m,
        lambda_3=benchmark.params.lambda_3,
        mu=benchmark.params.mu,
    )


def resonance_diagnostic_eta_grid() -> np.ndarray:
    coarse = np.linspace(0.18, 16.6, 180)
    refined: list[np.ndarray] = []
    widths = (0.28, 0.65, 1.35)
    counts = (220, 300, 420)
    for eta0, width, count in zip(ETA_RESONANCES, widths, counts):
        refined.append(np.linspace(max(0.05, eta0 - width), eta0 + width, count))
    grid = np.unique(np.concatenate([coarse, *refined]))
    return np.sort(grid.astype(float))


def append_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_simple_yaml(path: Path, data: dict[str, Any]) -> None:
    lines: list[str] = []
    for key, value in data.items():
        if isinstance(value, bool):
            rendered = "true" if value else "false"
        elif isinstance(value, (int, float)):
            rendered = repr(value)
        elif isinstance(value, list):
            rendered = repr(value)
        else:
            rendered = repr(str(value))
        lines.append(f"{key}: {rendered}\n")
    path.write_text("".join(lines), encoding="utf-8")


def sommerfeld_standard_at_alpha(benchmark: Benchmark, alpha: float, velocity: float) -> float:
    params = params_with_alpha(benchmark, alpha)
    return float(solve_sommerfeld_yukawa(params, velocity).S)


def locate_resonance_bands(alpha: np.ndarray, s_standard: np.ndarray, rho: float) -> list[ResonanceBand]:
    bands: list[ResonanceBand] = []
    for index, eta0 in enumerate(ETA_RESONANCES, start=1):
        alpha0 = rho * eta0
        if index == 1:
            half_window = 0.004
        elif index == 2:
            half_window = 0.007
        else:
            half_window = 0.015
        mask = (alpha >= alpha0 - half_window) & (alpha <= alpha0 + half_window)
        if not np.any(mask):
            raise RuntimeError(f"Could not build search window for resonance n={index}")
        local_alpha = alpha[mask]
        local_s = s_standard[mask]
        peak_offset = int(np.nanargmax(local_s))
        peak_alpha = float(local_alpha[peak_offset])
        peak_value = float(local_s[peak_offset])
        edge_level = 1.0 + 0.15 * max(peak_value - 1.0, 0.0)
        left_offset = peak_offset
        while left_offset > 0 and local_s[left_offset] > edge_level:
            left_offset -= 1
        right_offset = peak_offset
        while right_offset < local_s.size - 1 and local_s[right_offset] > edge_level:
            right_offset += 1
        bands.append(
            ResonanceBand(
                n=index,
                alpha_hulthen=float(alpha0),
                alpha_peak=peak_alpha,
                alpha_left=float(local_alpha[left_offset]),
                alpha_right=float(local_alpha[right_offset]),
                S_peak=peak_value,
            )
        )
    return bands


def refine_third_resonance_peak(
    benchmark: Benchmark,
    initial_band: ResonanceBand,
    *,
    velocity: float,
    tolerance: float = 1.0e-7,
    max_rounds: int = 8,
) -> tuple[float, float]:
    left = initial_band.alpha_left
    right = initial_band.alpha_right
    previous_peak: float | None = None
    best_alpha = initial_band.alpha_peak
    best_s = initial_band.S_peak

    for round_index in range(max_rounds):
        count = 151 * (2**round_index)
        alpha_grid = np.linspace(left, right, count)
        s_grid = np.asarray(
            [sommerfeld_standard_at_alpha(benchmark, float(alpha), velocity) for alpha in alpha_grid],
            dtype=float,
        )
        peak_index = int(np.nanargmax(s_grid))
        best_alpha = float(alpha_grid[peak_index])
        best_s = float(s_grid[peak_index])
        if previous_peak is not None and abs(best_alpha - previous_peak) <= tolerance:
            return best_alpha, best_s
        previous_peak = best_alpha
        if 0 < peak_index < alpha_grid.size - 1:
            step = float(alpha_grid[1] - alpha_grid[0])
            left = max(float(alpha_grid[peak_index - 1]) - step, initial_band.alpha_left)
            right = min(float(alpha_grid[peak_index + 1]) + step, initial_band.alpha_right)
        else:
            left = max(best_alpha - 5.0e-4, initial_band.alpha_left)
            right = min(best_alpha + 5.0e-4, initial_band.alpha_right)
    return best_alpha, best_s


def crossing_alpha(
    alpha: np.ndarray,
    s_standard: np.ndarray,
    *,
    threshold: float,
    side: str,
) -> float | None:
    if side == "left":
        for index in range(alpha.size - 1, 0, -1):
            y0 = float(s_standard[index - 1])
            y1 = float(s_standard[index])
            if (y0 - threshold) * (y1 - threshold) <= 0.0 and y0 != y1:
                x0 = float(alpha[index - 1])
                x1 = float(alpha[index])
                return x0 + (threshold - y0) * (x1 - x0) / (y1 - y0)
        return None
    if side == "right":
        for index in range(alpha.size - 1):
            y0 = float(s_standard[index])
            y1 = float(s_standard[index + 1])
            if (y0 - threshold) * (y1 - threshold) <= 0.0 and y0 != y1:
                x0 = float(alpha[index])
                x1 = float(alpha[index + 1])
                return x0 + (threshold - y0) * (x1 - x0) / (y1 - y0)
        return None
    raise ValueError("side must be 'left' or 'right'")


def choose_third_resonance_slices(
    benchmark: Benchmark,
    band: ResonanceBand,
    *,
    velocity: float,
) -> ThirdResonanceSelection:
    alpha_peak, s_peak = refine_third_resonance_peak(benchmark, band, velocity=velocity)
    half_width = max(0.006, 0.6 * (band.alpha_right - band.alpha_left))
    alpha_grid = np.linspace(max(1.0e-4, alpha_peak - half_width), alpha_peak + half_width, 2201)
    s_grid = np.asarray(
        [sommerfeld_standard_at_alpha(benchmark, float(alpha), velocity) for alpha in alpha_grid],
        dtype=float,
    )
    peak_index = int(np.nanargmax(s_grid))
    alpha_peak = float(alpha_grid[peak_index])
    s_peak = float(s_grid[peak_index])

    for fraction in (0.1, 0.2):
        threshold = fraction * s_peak
        alpha_left = crossing_alpha(alpha_grid[: peak_index + 1], s_grid[: peak_index + 1], threshold=threshold, side="left")
        alpha_right = crossing_alpha(alpha_grid[peak_index:], s_grid[peak_index:], threshold=threshold, side="right")
        if alpha_left is None or alpha_right is None:
            continue
        if alpha_peak - alpha_left > 0.0008 and alpha_right - alpha_peak > 0.0008:
            return ThirdResonanceSelection(
                alpha_left=float(alpha_left),
                alpha_peak=alpha_peak,
                alpha_right=float(alpha_right),
                S_peak=s_peak,
                criterion_label=f"S(v=1e-4) = {fraction:.1f} * S_peak",
                criterion_fraction=float(fraction),
            )

    raise RuntimeError("Could not determine stable third-resonance left/right points")


def run_resonance_diagnostic(
    benchmark: Benchmark,
    output_dir: Path,
) -> tuple[Path, list[ResonanceBand], ThirdResonanceSelection]:
    eta_grid = resonance_diagnostic_eta_grid()
    rows: list[dict[str, Any]] = []
    alpha_values: list[float] = []
    s_values: list[float] = []
    for eta in eta_grid:
        alpha = benchmark.params.r * float(eta)
        params = params_with_alpha(benchmark, alpha)
        solution = solve_sommerfeld_yukawa(params, DIAGNOSTIC_V)
        alpha_values.append(alpha)
        s_values.append(float(solution.S))
        rows.append(
            {
                "alpha": f"{alpha:.16e}",
                "eta": f"{eta:.16e}",
                "velocity": f"{DIAGNOSTIC_V:.16e}",
                "S_standard": f"{solution.S:.16e}",
            }
        )
    alpha_array = np.asarray(alpha_values, dtype=float)
    s_array = np.asarray(s_values, dtype=float)
    bands = locate_resonance_bands(alpha_array, s_array, benchmark.params.r)
    third_selection = choose_third_resonance_slices(
        benchmark,
        bands[2],
        velocity=DIAGNOSTIC_V,
    )
    diagnostic_csv = output_dir / "alpha_resonance_diagnostic.csv"
    append_rows(diagnostic_csv, ["alpha", "eta", "velocity", "S_standard"], rows)
    write_simple_yaml(
        output_dir / "benchmark.yaml",
        {
            "benchmark_name": benchmark.name,
            "benchmark_description": benchmark.description,
            "M": benchmark.params.M,
            "mphi": benchmark.params.mphi,
            "rho": benchmark.params.r,
            "mu": benchmark.params.mu,
            "alpha_benchmark": benchmark.params.alpha,
            "Re_u": benchmark.u_msbar.real,
            "Im_u": benchmark.u_msbar.imag,
            "uhat_re": benchmark.uhat_re,
            "uhat_im": benchmark.uhat_im,
            "diagnostic_velocity": DIAGNOSTIC_V,
            "diagnostic_csv": str(diagnostic_csv),
            "alpha_left": third_selection.alpha_left,
            "alpha_peak": third_selection.alpha_peak,
            "alpha_right": third_selection.alpha_right,
            "S_peak": third_selection.S_peak,
            "left_right_criterion": third_selection.criterion_label,
            "resonance_bands": [
                {
                    "n": band.n,
                    "alpha_hulthen": band.alpha_hulthen,
                    "alpha_peak": band.alpha_peak,
                    "alpha_left": band.alpha_left,
                    "alpha_right": band.alpha_right,
                    "S_peak": band.S_peak,
                }
                for band in bands
            ],
        },
    )
    return diagnostic_csv, bands, third_selection


def print_benchmark(benchmark: Benchmark) -> None:
    print("Selected benchmark")
    print(f"  name      = {benchmark.name}")
    print(f"  source    = {benchmark.description}")
    print(f"  M         = {benchmark.params.M:.8e} GeV")
    print(f"  mphi      = {benchmark.params.mphi:.8e} GeV")
    print(f"  rho       = {benchmark.params.r:.8e}")
    print(f"  mu        = {benchmark.params.mu:.8e} GeV")
    print(f"  alpha     = {benchmark.params.alpha:.8e}")
    print(f"  eta       = {benchmark.params.alpha / benchmark.params.r:.8e}")
    print(f"  Re_u      = {benchmark.u_msbar.real:.8e} GeV^-2")
    print(f"  Im_u      = {benchmark.u_msbar.imag:.8e} GeV^-2")
    print(f"  uhat_re   = {benchmark.uhat_re:.8e}")
    print(f"  uhat_im   = {benchmark.uhat_im:.8e}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    benchmark = build_validated_eta3_benchmark()
    print_benchmark(benchmark)
    diagnostic_csv, bands, third_selection = run_resonance_diagnostic(benchmark, args.output_dir)
    print(f"Diagnostic CSV written to {diagnostic_csv}")
    for band in bands:
        print(
            f"  n={band.n}: alpha_peak={band.alpha_peak:.8e}, "
            f"band=[{band.alpha_left:.8e}, {band.alpha_right:.8e}], "
            f"S_peak={band.S_peak:.8e}"
        )
    print(
        "Third-resonance scan anchors: "
        f"alpha_left={third_selection.alpha_left:.8e}, "
        f"alpha_peak={third_selection.alpha_peak:.8e}, "
        f"alpha_right={third_selection.alpha_right:.8e}, "
        f"S_peak={third_selection.S_peak:.8e}, "
        f"criterion={third_selection.criterion_label}"
    )
    if args.mode == "full":
        raise NotImplementedError(
            "The expensive full alpha/Re u/Im u scans are intentionally held back until the cheap diagnostic resonance plot is reviewed."
        )
    print("Stopped after the cheap resonance diagnostic as requested.")


if __name__ == "__main__":
    main()
