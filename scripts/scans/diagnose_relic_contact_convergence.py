#!/usr/bin/env python3
"""Diagnose relic-scan convergence near the third Yukawa resonance."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simp.boltzmann import solve_boltzmann_from_sigma_grid
from simp.gstar import load_sqrt_gstar_table
from simp.parameters import ModelParams
from simp.sommerfeld import G_MSbar_zero_E, solve_sommerfeld_yukawa
from simp.tree_level import sigma_ann_v_tree
from simp.universal_kernels import (
    LongDistanceThermalCache,
    build_long_distance_thermal_cache,
    full_sigma_grids_from_u_values,
    y_nodes_and_weights,
)

BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"
PILOT_OUTPUT_DIR = REPO_ROOT / "outputs" / "relic_1d"
DEFAULT_GSTAR_TABLE = REPO_ROOT / "data" / "external" / "geff_heff_Borsanyi.dat"

TARGET_XFINALS = (1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8)
XFINAL_THRESHOLD = 5.0e-3
VELOCITY_THRESHOLD = 5.0e-3
THERMAL_THRESHOLD = 5.0e-3
ODE_THRESHOLD = 2.0e-3
TOTAL_THRESHOLD = 1.0e-2
Y_MAX = 8.0
LOW_Y_SPLIT = 1.0


@dataclass(frozen=True)
class NumericalSettings:
    x_initial: float
    x_final: float
    x_points_per_decade: int
    y_max: float
    n_y_nodes: int
    low_v_factor: int
    rtol: float
    atol: float


@dataclass(frozen=True)
class RepresentativePoint:
    scan: str
    label: str
    alpha: float
    re_u: float
    im_u: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-yaml", type=Path, default=BENCHMARK_YAML)
    parser.add_argument("--pilot-output-dir", type=Path, default=PILOT_OUTPUT_DIR)
    parser.add_argument("--sqrt-gstar-table", type=Path, default=DEFAULT_GSTAR_TABLE)
    parser.add_argument("--output-dir", type=Path, default=PILOT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) // 2))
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


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_params(alpha: float, metadata: dict[str, Any]) -> ModelParams:
    mass = float(metadata["M"])
    return ModelParams(
        M=mass,
        mphi=float(metadata["mphi"]),
        kappa=mass * math.sqrt(4.0 * math.pi * alpha),
        lambda_h=0.1,
        lambda_m=1.0,
        lambda_3=0.0,
        mu=float(metadata["mu"]),
    )


def representative_points(metadata: dict[str, Any], output_dir: Path) -> list[RepresentativePoint]:
    alpha_rows = load_csv_rows(output_dir / "relic_vs_alpha.csv")
    re_u_rows = load_csv_rows(output_dir / "relic_vs_re_u.csv")
    im_u_rows = load_csv_rows(output_dir / "relic_vs_im_u.csv")

    alpha_special = max(
        alpha_rows,
        key=lambda row: abs(float(row["omega_full_over_standard"]) - 1.0),
    )
    re_u_min = min(re_u_rows, key=lambda row: float(row["omega_full"]))
    re_u_max = max(re_u_rows, key=lambda row: float(row["omega_full"]))
    points = [
        RepresentativePoint("alpha", "alpha_left", float(metadata["alpha_left"]), float(metadata["Re_u"]), float(metadata["Im_u"])),
        RepresentativePoint("alpha", "alpha_peak", float(metadata["alpha_peak"]), float(metadata["Re_u"]), float(metadata["Im_u"])),
        RepresentativePoint("alpha", "alpha_right", float(metadata["alpha_right"]), float(metadata["Re_u"]), float(metadata["Im_u"])),
        RepresentativePoint("alpha", "alpha_max_ratio_shift", float(alpha_special["alpha"]), float(metadata["Re_u"]), float(metadata["Im_u"])),
        RepresentativePoint("re_u", "re_u_zero", float(metadata["alpha_peak"]), 0.0, float(metadata["Im_u"])),
        RepresentativePoint("re_u", "re_u_benchmark", float(metadata["alpha_peak"]), float(metadata["Re_u"]), float(metadata["Im_u"])),
        RepresentativePoint("re_u", "re_u_min_omega_full", float(metadata["alpha_peak"]), float(re_u_min["re_u_GeV_m2"]), float(metadata["Im_u"])),
        RepresentativePoint("re_u", "re_u_max_omega_full", float(metadata["alpha_peak"]), float(re_u_max["re_u_GeV_m2"]), float(metadata["Im_u"])),
        RepresentativePoint("im_u", "im_u_min", float(metadata["alpha_peak"]), float(metadata["Re_u"]), float(im_u_rows[0]["im_u_GeV_m2"])),
        RepresentativePoint("im_u", "im_u_benchmark", float(metadata["alpha_peak"]), float(metadata["Re_u"]), float(metadata["Im_u"])),
        RepresentativePoint("im_u", "im_u_max", float(metadata["alpha_peak"]), float(metadata["Re_u"]), float(im_u_rows[-1]["im_u_GeV_m2"])),
    ]
    return points


def x_grid(settings: NumericalSettings, *, local_refine: bool = False) -> np.ndarray:
    decades = math.log10(settings.x_final / settings.x_initial)
    count = max(2, int(math.ceil(settings.x_points_per_decade * decades)) + 1)
    base = np.logspace(math.log10(settings.x_initial), math.log10(settings.x_final), count)
    if not local_refine:
        return base

    center = math.sqrt(20.0 * 2000.0)
    left = max(settings.x_initial, center / 8.0)
    right = min(settings.x_final, center * 8.0)
    if right <= left:
        return base
    local_count = max(8, 4 * settings.x_points_per_decade)
    local = np.logspace(math.log10(left), math.log10(right), local_count)
    return np.unique(np.concatenate([base, local]))


def panelised_y_nodes_and_weights(y_max: float, n_y_nodes: int, low_v_factor: int) -> tuple[np.ndarray, np.ndarray]:
    if low_v_factor <= 1:
        return y_nodes_and_weights(y_max, n_y_nodes)
    low_nodes, low_weights = y_nodes_and_weights(LOW_Y_SPLIT, low_v_factor * n_y_nodes)
    high_nodes, high_weights = y_nodes_and_weights(y_max - LOW_Y_SPLIT, n_y_nodes)
    high_nodes = high_nodes + LOW_Y_SPLIT
    y_nodes = np.concatenate([low_nodes, high_nodes])
    y_weights = np.concatenate([low_weights, high_weights])
    order = np.argsort(y_nodes)
    return y_nodes[order], y_weights[order]


def build_cache_with_custom_y(
    params: ModelParams,
    xvals: np.ndarray,
    *,
    y_max: float,
    n_y_nodes: int,
    low_v_factor: int,
) -> LongDistanceThermalCache:
    if low_v_factor <= 1:
        return build_long_distance_thermal_cache(params, xvals, y_max=y_max, n_y_nodes=n_y_nodes)

    y_nodes, y_weights = panelised_y_nodes_and_weights(y_max, n_y_nodes, low_v_factor)
    thermal_kernel_standard = np.zeros((xvals.size, y_nodes.size), dtype=float)
    green_msbar = np.zeros((xvals.size, y_nodes.size), dtype=complex)
    norm = 4.0 / math.sqrt(math.pi)
    for i, x in enumerate(xvals):
        inv_sqrt_x = 1.0 / math.sqrt(float(x))
        for j, (y, weight) in enumerate(zip(y_nodes, y_weights)):
            v = float(y * inv_sqrt_x)
            solution = solve_sommerfeld_yukawa(params, v)
            green_msbar[i, j] = G_MSbar_zero_E(params, v, solution=solution)
            thermal_kernel_standard[i, j] = (
                norm * float(weight) * float(y**2) * math.exp(-(float(y) ** 2)) * solution.S
            )
    return LongDistanceThermalCache(
        params=params,
        x_grid=xvals,
        y_nodes=y_nodes,
        y_weights=y_weights,
        thermal_kernel_standard=thermal_kernel_standard,
        green_msbar=green_msbar,
    )


def solve_point(
    point: RepresentativePoint,
    metadata: dict[str, Any],
    settings: NumericalSettings,
    *,
    local_x_refine: bool = False,
) -> dict[str, Any]:
    params = build_params(point.alpha, metadata)
    sigma_tree = sigma_ann_v_tree(params) if point.scan != "im_u" else -4.0 * point.im_u
    if sigma_tree <= 0.0:
        raise ValueError(f"non-positive sigma_tree at {point.label}")
    xvals = x_grid(settings, local_refine=local_x_refine)
    cache = build_cache_with_custom_y(
        params,
        xvals,
        y_max=settings.y_max,
        n_y_nodes=settings.n_y_nodes,
        low_v_factor=settings.low_v_factor,
    )
    sigma_standard = sigma_tree * cache.standard_reduced_sigma_grid
    u_override = complex(point.re_u, point.im_u)
    sigma_full = full_sigma_grids_from_u_values(cache, np.array([u_override], dtype=complex), sigma_tree)[0]
    table_path = REPO_ROOT / "data" / "external" / "geff_heff_Borsanyi.dat"
    standard = solve_boltzmann_from_sigma_grid(
        params,
        xvals,
        sigma_standard,
        gstar_mode="table",
        sqrt_gstar_table=table_path,
        use_table_heff_for_yeq=True,
        rtol=settings.rtol,
        atol=settings.atol,
    )
    full = solve_boltzmann_from_sigma_grid(
        params,
        xvals,
        sigma_full,
        gstar_mode="table",
        sqrt_gstar_table=table_path,
        use_table_heff_for_yeq=True,
        rtol=settings.rtol,
        atol=settings.atol,
    )
    return {
        "params": params,
        "sigma_tree": sigma_tree,
        "cache": cache,
        "standard": standard,
        "full": full,
        "settings": settings,
        "local_x_refine": local_x_refine,
    }


def solve_point_task(args: tuple[RepresentativePoint, dict[str, Any], NumericalSettings, bool]) -> tuple[RepresentativePoint, dict[str, Any]]:
    point, metadata, settings, local_x_refine = args
    return point, solve_point(point, metadata, settings, local_x_refine=local_x_refine)


def solve_many(
    points: list[RepresentativePoint],
    metadata: dict[str, Any],
    settings: NumericalSettings,
    *,
    local_x_refine: bool,
    workers: int,
) -> dict[str, dict[str, Any]]:
    tasks = [(point, metadata, settings, local_x_refine) for point in points]
    if workers <= 1:
        return {point.label: result for point, result in (solve_point_task(task) for task in tasks)}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return {point.label: result for point, result in pool.map(solve_point_task, tasks)}


def relative_change(new: float, old: float) -> float:
    return abs(new - old) / abs(new) if new != 0.0 else math.inf


def record_mode_rows(
    rows: list[dict[str, Any]],
    point: RepresentativePoint,
    study: str,
    setting_label: str,
    result: dict[str, Any],
    previous: dict[str, Any] | None,
) -> None:
    for mode_name in ("standard", "full"):
        mode = result[mode_name]
        previous_mode = previous[mode_name] if previous is not None else None
        omega = float(mode["omega_h2"])
        previous_omega = float(previous_mode["omega_h2"]) if previous_mode is not None else math.nan
        rel = relative_change(omega, previous_omega) if previous_mode is not None else math.nan
        rows.append(
            {
                "scan": point.scan,
                "point": point.label,
                "study": study,
                "setting": setting_label,
                "mode": mode_name,
                "alpha": point.alpha,
                "re_u": point.re_u,
                "im_u": point.im_u,
                "x_final": result["settings"].x_final,
                "x_points_per_decade": result["settings"].x_points_per_decade,
                "n_x_grid": len(mode["x"]),
                "n_y_nodes": result["settings"].n_y_nodes,
                "low_v_factor": result["settings"].low_v_factor,
                "rtol": result["settings"].rtol,
                "atol": result["settings"].atol,
                "Y_infinity": float(mode["Y_infinity"]),
                "omega_h2": omega,
                "relative_change_from_previous": rel,
                "final_dlogY_dlogx": float(mode["dlogY_dlogx"][-1]),
                "final_gamma_ann_over_H": float(mode["gamma_ann_over_H"][-1]),
                "final_sigma_v_thermal": float(mode["sigma_v_thermal"][-1]),
                "ode_method": str(mode["ode_method"]),
                "v_min_effective": float(np.min(result["cache"].y_nodes) / math.sqrt(result["settings"].x_final)),
                "v_max_effective": float(np.max(result["cache"].y_nodes) / math.sqrt(result["settings"].x_initial)),
                "y_min_node": float(np.min(result["cache"].y_nodes)),
                "y_max_node": float(np.max(result["cache"].y_nodes)),
                "local_x_refine": result["local_x_refine"],
            }
        )


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("no rows to save")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def study_xfinal(
    points: list[RepresentativePoint],
    metadata: dict[str, Any],
    rows: list[dict[str, Any]],
    workers: int,
) -> dict[str, dict[float, dict[str, Any]]]:
    outputs: dict[str, dict[float, dict[str, Any]]] = {}
    previous_by_point: dict[str, dict[str, Any] | None] = {point.label: None for point in points}
    for x_final in TARGET_XFINALS:
        settings = NumericalSettings(1.0, x_final, 10, Y_MAX, 8, 1, 1.0e-6, 1.0e-12)
        batch = solve_many(points, metadata, settings, local_x_refine=False, workers=workers)
        for point in points:
            result = batch[point.label]
            outputs.setdefault(point.label, {})[x_final] = result
            record_mode_rows(rows, point, "xfinal", f"xfinal_{x_final:.0e}", result, previous_by_point[point.label])
            previous_by_point[point.label] = result
    return outputs


def max_successive_shift(results: dict[str, dict[float, dict[str, Any]]], x_final: float, prev_xfinal: float) -> float:
    shifts: list[float] = []
    for point_runs in results.values():
        newer = point_runs[x_final]
        older = point_runs[prev_xfinal]
        for mode_name in ("standard", "full"):
            shifts.append(relative_change(float(newer[mode_name]["omega_h2"]), float(older[mode_name]["omega_h2"])))
    return max(shifts)


def choose_xfinal(results: dict[str, dict[float, dict[str, Any]]]) -> tuple[float, float]:
    for prev_xfinal, x_final in zip(TARGET_XFINALS[:-1], TARGET_XFINALS[1:]):
        if max_successive_shift(results, x_final, prev_xfinal) < XFINAL_THRESHOLD:
            return x_final, prev_xfinal
    return TARGET_XFINALS[-1], TARGET_XFINALS[-2]


def representative_thermal_centers(result: dict[str, Any]) -> tuple[float, float]:
    sigma = np.asarray(result["full"]["sigma_v_thermal"], dtype=float)
    xvals = np.asarray(result["full"]["x"], dtype=float)
    slopes = np.abs(np.gradient(np.log(sigma), np.log(xvals)))
    center = float(xvals[int(np.argmax(slopes))])
    return max(result["settings"].x_initial, center / 8.0), min(result["settings"].x_final, center * 8.0)


def study_thermal(
    points: list[RepresentativePoint],
    metadata: dict[str, Any],
    x_final: float,
    rows: list[dict[str, Any]],
    workers: int,
) -> tuple[dict[str, dict[str, Any]], float]:
    baseline = NumericalSettings(1.0, x_final, 10, Y_MAX, 8, 1, 1.0e-6, 1.0e-12)
    doubled = NumericalSettings(1.0, x_final, 16, Y_MAX, 8, 1, 1.0e-6, 1.0e-12)
    coarse_batch = solve_many(points, metadata, baseline, local_x_refine=False, workers=workers)
    fine_batch = solve_many(points, metadata, doubled, local_x_refine=False, workers=workers)
    local_batch = solve_many(points, metadata, baseline, local_x_refine=True, workers=workers)
    outputs: dict[str, dict[str, Any]] = {}
    max_rel = 0.0
    for point in points:
        coarse = coarse_batch[point.label]
        fine = fine_batch[point.label]
        local = local_batch[point.label]
        outputs[point.label] = {"coarse": coarse, "fine": fine, "local": local}
        record_mode_rows(rows, point, "thermal_grid", "thermal_coarse", coarse, None)
        record_mode_rows(rows, point, "thermal_grid", "thermal_2x", fine, coarse)
        record_mode_rows(rows, point, "thermal_grid", "thermal_local4x", local, coarse)
        for mode_name in ("standard", "full"):
            max_rel = max(
                max_rel,
                relative_change(float(fine[mode_name]["omega_h2"]), float(coarse[mode_name]["omega_h2"])),
                relative_change(float(local[mode_name]["omega_h2"]), float(coarse[mode_name]["omega_h2"])),
            )
    return outputs, max_rel


def study_velocity(
    points: list[RepresentativePoint],
    metadata: dict[str, Any],
    x_final: float,
    rows: list[dict[str, Any]],
    workers: int,
) -> tuple[dict[str, dict[str, Any]], float]:
    baseline = NumericalSettings(1.0, x_final, 20, Y_MAX, 8, 1, 1.0e-6, 1.0e-12)
    doubled = NumericalSettings(1.0, x_final, 20, Y_MAX, 16, 1, 1.0e-6, 1.0e-12)
    lowv = NumericalSettings(1.0, x_final, 20, Y_MAX, 8, 4, 1.0e-6, 1.0e-12)
    coarse_batch = solve_many(points, metadata, baseline, local_x_refine=False, workers=workers)
    dense_batch = solve_many(points, metadata, doubled, local_x_refine=False, workers=workers)
    lowv_batch = solve_many(points, metadata, lowv, local_x_refine=False, workers=workers)
    outputs: dict[str, dict[str, Any]] = {}
    max_rel = 0.0
    for point in points:
        coarse = coarse_batch[point.label]
        dense = dense_batch[point.label]
        local = lowv_batch[point.label]
        outputs[point.label] = {"coarse": coarse, "dense": dense, "local_lowv": local}
        record_mode_rows(rows, point, "velocity_grid", "velocity_base", coarse, None)
        record_mode_rows(rows, point, "velocity_grid", "velocity_2x", dense, coarse)
        record_mode_rows(rows, point, "velocity_grid", "velocity_lowv4x", local, coarse)
        for mode_name in ("standard", "full"):
            max_rel = max(
                max_rel,
                relative_change(float(dense[mode_name]["omega_h2"]), float(coarse[mode_name]["omega_h2"])),
                relative_change(float(local[mode_name]["omega_h2"]), float(coarse[mode_name]["omega_h2"])),
            )
    return outputs, max_rel


def study_ode(
    points: list[RepresentativePoint],
    metadata: dict[str, Any],
    x_final: float,
    rows: list[dict[str, Any]],
    workers: int,
) -> tuple[dict[str, dict[str, Any]], float]:
    base = NumericalSettings(1.0, x_final, 10, Y_MAX, 8, 1, 1.0e-6, 1.0e-12)
    tight = NumericalSettings(1.0, x_final, 10, Y_MAX, 8, 1, 1.0e-7, 1.0e-13)
    tighter = NumericalSettings(1.0, x_final, 10, Y_MAX, 8, 1, 1.0e-8, 1.0e-14)
    coarse_batch = solve_many(points, metadata, base, local_x_refine=False, workers=workers)
    fine_batch = solve_many(points, metadata, tight, local_x_refine=False, workers=workers)
    finest_batch = solve_many(points, metadata, tighter, local_x_refine=False, workers=workers)
    outputs: dict[str, dict[str, Any]] = {}
    max_rel = 0.0
    for point in points:
        coarse = coarse_batch[point.label]
        fine = fine_batch[point.label]
        finest = finest_batch[point.label]
        outputs[point.label] = {"base": coarse, "tight": fine, "tighter": finest}
        record_mode_rows(rows, point, "ode", "ode_base", coarse, None)
        record_mode_rows(rows, point, "ode", "ode_tight", fine, coarse)
        record_mode_rows(rows, point, "ode", "ode_tighter", finest, fine)
        for mode_name in ("standard", "full"):
            max_rel = max(
                max_rel,
                relative_change(float(fine[mode_name]["omega_h2"]), float(coarse[mode_name]["omega_h2"])),
                relative_change(float(finest[mode_name]["omega_h2"]), float(fine[mode_name]["omega_h2"])),
            )
    return outputs, max_rel


def final_combined_test(
    points: list[RepresentativePoint],
    metadata: dict[str, Any],
    settings: NumericalSettings,
    workers: int,
) -> float:
    sensitive_labels = {"alpha_peak", "alpha_max_ratio_shift", "re_u_max_omega_full", "im_u_max"}
    selected_points = [point for point in points if point.label in sensitive_labels]
    refined = NumericalSettings(
        settings.x_initial,
        settings.x_final,
        2 * settings.x_points_per_decade,
        settings.y_max,
        max(settings.n_y_nodes, 16),
        max(settings.low_v_factor, 4),
        settings.rtol / 10.0,
        settings.atol / 10.0,
    )
    base_batch = solve_many(selected_points, metadata, settings, local_x_refine=False, workers=workers)
    fine_batch = solve_many(selected_points, metadata, refined, local_x_refine=True, workers=workers)
    max_rel = 0.0
    for point in selected_points:
        base = base_batch[point.label]
        fine = fine_batch[point.label]
        for mode_name in ("standard", "full"):
            max_rel = max(
                max_rel,
                relative_change(float(fine[mode_name]["omega_h2"]), float(base[mode_name]["omega_h2"])),
            )
    return max_rel


def plot_y_figure(points: list[RepresentativePoint], selected: dict[str, dict[str, Any]], output: Path) -> None:
    fig, axes = plt.subplots(4, 3, figsize=(14, 14), sharex=True)
    axes_flat = axes.ravel()
    for ax in axes_flat[len(points) :]:
        ax.axis("off")
    for ax, point in zip(axes_flat, points):
        result = selected[point.label]["selected"]
        for mode_name, color in (("standard", "#1b9e77"), ("full", "#d95f02")):
            mode = result[mode_name]
            xvals = np.asarray(mode["x"], dtype=float)
            yvals = np.asarray(mode["Y"], dtype=float)
            ax.plot(xvals, yvals / yvals[-1], color=color, linewidth=1.5, label=f"{mode_name}: Y/Yinf")
            ax.plot(xvals, yvals, color=color, linestyle="--", alpha=0.5, linewidth=1.0, label=f"{mode_name}: Y")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.set_title(point.label)
    axes[0, 0].legend(fontsize=7, loc="best")
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$x=M/T$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$Y$, $Y/Y_\infty$")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_rates_figure(points: list[RepresentativePoint], selected: dict[str, dict[str, Any]], output: Path) -> None:
    fig, axes = plt.subplots(4, 3, figsize=(14, 14), sharex=True)
    axes_flat = axes.ravel()
    for ax in axes_flat[len(points) :]:
        ax.axis("off")
    for ax, point in zip(axes_flat, points):
        result = selected[point.label]["selected"]
        twin = ax.twinx()
        for mode_name, color in (("standard", "#1b9e77"), ("full", "#d95f02")):
            mode = result[mode_name]
            xvals = np.asarray(mode["x"], dtype=float)
            ax.plot(xvals, mode["sigma_v_thermal"], color=color, linewidth=1.5, label=f"{mode_name}: <sv>")
            twin.plot(xvals, mode["gamma_ann_over_H"], color=color, linestyle="--", linewidth=1.0, alpha=0.75)
        ax.set_xscale("log")
        ax.set_yscale("log")
        twin.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.set_title(point.label)
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$x=M/T$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\langle \sigma v_{\rm rel} \rangle$")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    metadata = load_simple_yaml(args.benchmark_yaml)
    table = load_sqrt_gstar_table(args.sqrt_gstar_table)
    if table.heff is None:
        raise ValueError(f"{args.sqrt_gstar_table} must provide heff for this diagnostic workflow")

    points = representative_points(metadata, args.pilot_output_dir)
    diagnostic_rows: list[dict[str, Any]] = []

    print("Running x_final study...", flush=True)
    xfinal_results = study_xfinal(points, metadata, diagnostic_rows, args.workers)
    selected_xfinal, previous_xfinal = choose_xfinal(xfinal_results)

    print(f"Selected provisional x_final={selected_xfinal:.0e}", flush=True)
    print("Running thermal-grid study...", flush=True)
    thermal_results, epsilon_thermal = study_thermal(points, metadata, selected_xfinal, diagnostic_rows, args.workers)
    print("Running velocity-grid study...", flush=True)
    velocity_results, epsilon_velocity = study_velocity(points, metadata, selected_xfinal, diagnostic_rows, args.workers)
    print("Running ODE-tolerance study...", flush=True)
    ode_results, epsilon_ode = study_ode(points, metadata, selected_xfinal, diagnostic_rows, args.workers)
    epsilon_xfinal = max_successive_shift(xfinal_results, selected_xfinal, previous_xfinal)

    selected_settings = NumericalSettings(
        1.0,
        selected_xfinal,
        16 if epsilon_thermal > THERMAL_THRESHOLD else 10,
        Y_MAX,
        16 if epsilon_velocity > VELOCITY_THRESHOLD else 8,
        4 if epsilon_velocity > VELOCITY_THRESHOLD else 1,
        1.0e-7 if epsilon_ode > ODE_THRESHOLD else 1.0e-6,
        1.0e-13 if epsilon_ode > ODE_THRESHOLD else 1.0e-12,
    )
    print("Running selected-setting curves...", flush=True)
    selected_batch = solve_many(points, metadata, selected_settings, local_x_refine=False, workers=args.workers)
    selected_curves = {point.label: {"selected": selected_batch[point.label]} for point in points}
    print("Running combined refinement check...", flush=True)
    combined_variation = final_combined_test(points, metadata, selected_settings, args.workers)

    save_csv(args.output_dir / "convergence_diagnostics.csv", diagnostic_rows)
    plot_y_figure(points, selected_curves, args.output_dir / "convergence_Y_vs_x.png")
    plot_rates_figure(points, selected_curves, args.output_dir / "convergence_rates_vs_x.png")

    summary_lines = [
        "Relic convergence diagnostics\n",
        "============================\n\n",
        "Current scan convergence metric mixes effects.\n",
        "It compares the main and convergence runs in scripts/scans/scan_relic_contact_1d.py using omega_h2.\n",
        "The compared runs differ simultaneously in x_final, n_x_average, and n_y_nodes.\n",
        "The relative change is |Omega_convergence - Omega_main| / Omega_convergence.\n",
        "That means the denominator is the tighter run, but the metric is not x_final-only.\n\n",
        f"Representative points: {', '.join(point.label for point in points)}\n",
        f"Selected x_final = {selected_xfinal:.0e} based on the smallest tested x_final with max successive shift < {XFINAL_THRESHOLD:.3%}, when available.\n",
        f"Compared with previous x_final = {previous_xfinal:.0e}\n",
        f"epsilon_xfinal = {epsilon_xfinal:.6e}\n",
        f"epsilon_velocity_grid = {epsilon_velocity:.6e}\n",
        f"epsilon_thermal_grid = {epsilon_thermal:.6e}\n",
        f"epsilon_ODE = {epsilon_ode:.6e}\n",
        f"combined_refinement_variation = {combined_variation:.6e}\n\n",
    ]
    if epsilon_xfinal >= max(epsilon_velocity, epsilon_thermal, epsilon_ode):
        summary_lines.append("Dominant source: late-time physical evolution with x_final, not a local resonance-grid failure.\n")
    elif epsilon_velocity >= max(epsilon_thermal, epsilon_ode):
        summary_lines.append("Dominant source: low-velocity quadrature resolution.\n")
    elif epsilon_thermal >= epsilon_ode:
        summary_lines.append("Dominant source: thermal x-grid interpolation.\n")
    else:
        summary_lines.append("Dominant source: ODE tolerance / solver settings.\n")
    summary_lines.append(
        "The long-distance cache evaluates the Sommerfeld solution directly at each thermal quadrature node, so there is no separate sigma(v) table extrapolation in this workflow.\n"
    )
    summary_lines.append(
        f"The recommended production setting is x_final={selected_settings.x_final:.0e}, x_points_per_decade={selected_settings.x_points_per_decade}, "
        f"n_y_nodes={selected_settings.n_y_nodes}, low_v_factor={selected_settings.low_v_factor}, "
        f"rtol={selected_settings.rtol:.1e}, atol={selected_settings.atol:.1e}.\n"
    )
    if combined_variation < TOTAL_THRESHOLD:
        summary_lines.append("The selected settings satisfy the <1% combined-variation target at the representative points.\n")
    else:
        summary_lines.append("The selected settings do not yet satisfy the <1% combined-variation target at the representative points.\n")
    (args.output_dir / "convergence_summary.txt").write_text("".join(summary_lines), encoding="utf-8")

    production_settings = {
        "x_initial": selected_settings.x_initial,
        "x_final": selected_settings.x_final,
        "ODE_method": "adaptive fallback: Radau -> BDF -> LSODA -> RK45 -> BDF(relaxed)",
        "rtol": selected_settings.rtol,
        "atol": selected_settings.atol,
        "velocity_grid_range": [0.0, selected_settings.y_max],
        "velocity_grid_point_count": int(selected_settings.n_y_nodes * (selected_settings.low_v_factor + 1) if selected_settings.low_v_factor > 1 else selected_settings.n_y_nodes),
        "effective_v_min_at_x_final": float(np.min(selected_curves[points[0].label]["selected"]["cache"].y_nodes) / math.sqrt(selected_settings.x_final)),
        "effective_v_scale_target": "v ~ y/sqrt(x)",
        "thermal_grid_range": [selected_settings.x_initial, selected_settings.x_final],
        "thermal_grid_point_count": int(len(selected_curves[points[0].label]["selected"]["standard"]["x"])),
        "g_star_heff_table": str(args.sqrt_gstar_table),
        "interpolation_method": "log-space PCHIP for sqrt(gstar), heff(T), and sigma_v(x)",
        "convergence_thresholds": {
            "epsilon_xfinal": XFINAL_THRESHOLD,
            "epsilon_velocity_grid": VELOCITY_THRESHOLD,
            "epsilon_thermal_grid": THERMAL_THRESHOLD,
            "epsilon_ODE": ODE_THRESHOLD,
            "combined": TOTAL_THRESHOLD,
        },
    }
    write_simple_yaml(args.output_dir / "production_settings.yaml", production_settings)

    print(f"wrote {args.output_dir / 'convergence_diagnostics.csv'}")
    print(f"wrote {args.output_dir / 'convergence_summary.txt'}")
    print(f"wrote {args.output_dir / 'convergence_Y_vs_x.png'}")
    print(f"wrote {args.output_dir / 'convergence_rates_vs_x.png'}")
    print(f"wrote {args.output_dir / 'production_settings.yaml'}")


if __name__ == "__main__":
    main()
