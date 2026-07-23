#!/usr/bin/env python3
"""Relic-abundance 1D scans matching the contact-ratio figures."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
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

import numpy as np

from simp.boltzmann import solve_boltzmann_from_sigma_grid
from simp.gstar import inspect_sqrt_gstar_table, load_sqrt_gstar_table
from simp.parameters import ModelParams
from simp.tree_level import sigma_ann_v_tree
from simp.universal_kernels import build_long_distance_thermal_cache, full_sigma_grids_from_u_values

BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "relic_1d"
DEFAULT_GSTAR_TABLE = REPO_ROOT / "data" / "external" / "geff_heff_Borsanyi.dat"


@dataclass(frozen=True)
class ScanConfig:
    pilot: bool
    x_initial: float
    x_final: float
    x_final_convergence: float
    n_x_average: int
    n_x_average_convergence: int
    y_max: float
    n_y_nodes: int
    n_y_nodes_convergence: int
    rtol: float
    atol: float
    use_table_heff_for_yeq: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Run a reduced pilot grid first.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument("--benchmark-yaml", type=Path, default=BENCHMARK_YAML)
    parser.add_argument("--sqrt-gstar-table", type=Path, default=DEFAULT_GSTAR_TABLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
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


def build_config(pilot: bool, table_has_heff: bool) -> ScanConfig:
    if pilot:
        return ScanConfig(
            pilot=True,
            x_initial=1.0,
            x_final=1.0e5,
            x_final_convergence=1.0e6,
            n_x_average=48,
            n_x_average_convergence=64,
            y_max=8.0,
            n_y_nodes=8,
            n_y_nodes_convergence=10,
            rtol=1.0e-6,
            atol=1.0e-12,
            use_table_heff_for_yeq=table_has_heff,
        )
    return ScanConfig(
        pilot=False,
        x_initial=1.0,
        x_final=1.0e5,
        x_final_convergence=1.0e6,
        n_x_average=96,
        n_x_average_convergence=128,
        y_max=8.0,
        n_y_nodes=14,
        n_y_nodes_convergence=18,
        rtol=1.0e-6,
        atol=1.0e-12,
        use_table_heff_for_yeq=table_has_heff,
    )


def x_grid(config: ScanConfig, *, convergence: bool = False) -> np.ndarray:
    n_points = config.n_x_average_convergence if convergence else config.n_x_average
    x_final = config.x_final_convergence if convergence else config.x_final
    return np.logspace(np.log10(config.x_initial), np.log10(x_final), n_points)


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


def alpha_grid(metadata: dict[str, Any], pilot: bool) -> np.ndarray:
    alpha_left = float(metadata["alpha_left"])
    alpha_peak = float(metadata["alpha_peak"])
    alpha_right = float(metadata["alpha_right"])
    coarse = np.linspace(alpha_left - 0.002, alpha_right + 0.002, 81 if pilot else 181)
    dense_peak = np.linspace(alpha_peak - 0.0015, alpha_peak + 0.0015, 240 if pilot else 700)
    dense_band = np.linspace(alpha_left - 0.0004, alpha_right + 0.0004, 180 if pilot else 500)
    grid = np.unique(np.concatenate([coarse, dense_peak, dense_band]))
    if pilot:
        keep = np.linspace(0, grid.size - 1, 55, dtype=int)
        grid = np.unique(grid[keep])
    return np.sort(grid.astype(float))


def re_u_grid(metadata: dict[str, Any], pilot: bool) -> np.ndarray:
    benchmark = float(metadata["uhat_re"])
    if pilot:
        coarse = np.linspace(-20.0, 20.0, 61)
        refined = np.linspace(benchmark - 2.0, benchmark + 2.0, 81)
        zero_refined = np.linspace(-2.0, 2.0, 81)
    else:
        coarse = np.linspace(-20.0, 20.0, 401)
        refined = np.linspace(benchmark - 2.0, benchmark + 2.0, 241)
        zero_refined = np.linspace(-2.0, 2.0, 241)
    grid = np.unique(np.concatenate([coarse, refined, zero_refined, np.array([0.0, benchmark])]))
    return np.sort(grid.astype(float))


def im_u_grid(metadata: dict[str, Any], pilot: bool) -> np.ndarray:
    benchmark = float(metadata["uhat_im"])
    count = 41 if pilot else 121
    grid = np.logspace(np.log10(0.1 * benchmark), np.log10(10.0 * benchmark), count)
    grid = np.unique(np.concatenate([grid, np.array([benchmark])]))
    return np.sort(grid.astype(float))


def solve_from_sigma_grid(
    params: ModelParams,
    sigma_grid: np.ndarray,
    xvals: np.ndarray,
    table_path: Path,
    config: ScanConfig,
) -> dict[str, Any]:
    return solve_boltzmann_from_sigma_grid(
        params,
        xvals,
        sigma_grid,
        gstar_mode="table",
        sqrt_gstar_table=table_path,
        use_table_heff_for_yeq=config.use_table_heff_for_yeq,
        rtol=config.rtol,
        atol=config.atol,
    )


def convergence_status(reference: float, check: float) -> tuple[float, str]:
    rel = abs(check - reference) / abs(reference) if reference != 0.0 else math.inf
    return rel, "ok" if rel <= 1.0e-2 else "warn_convergence"


def alpha_point_task(alpha: float, metadata: dict[str, Any], config: ScanConfig, table_path: Path) -> dict[str, Any]:
    params = build_params(alpha, metadata)
    u_override = complex(float(metadata["Re_u"]), float(metadata["Im_u"]))
    sigma_tree = sigma_ann_v_tree(params)

    x_main = x_grid(config)
    cache_main = build_long_distance_thermal_cache(
        params,
        x_main,
        y_max=config.y_max,
        n_y_nodes=config.n_y_nodes,
    )
    sigma_tree_grid = np.full_like(x_main, sigma_tree, dtype=float)
    sigma_standard_grid = sigma_tree * cache_main.standard_reduced_sigma_grid
    sigma_full_grid = full_sigma_grids_from_u_values(cache_main, np.array([u_override], dtype=complex), sigma_tree)[0]

    tree_main = solve_from_sigma_grid(params, sigma_tree_grid, x_main, table_path, config)
    standard_main = solve_from_sigma_grid(params, sigma_standard_grid, x_main, table_path, config)
    full_main = solve_from_sigma_grid(params, sigma_full_grid, x_main, table_path, config)

    x_conv = x_grid(config, convergence=True)
    cache_conv = build_long_distance_thermal_cache(
        params,
        x_conv,
        y_max=config.y_max,
        n_y_nodes=config.n_y_nodes_convergence,
    )
    sigma_tree_grid_conv = np.full_like(x_conv, sigma_tree, dtype=float)
    sigma_standard_grid_conv = sigma_tree * cache_conv.standard_reduced_sigma_grid
    sigma_full_grid_conv = full_sigma_grids_from_u_values(cache_conv, np.array([u_override], dtype=complex), sigma_tree)[0]

    tree_conv = solve_from_sigma_grid(params, sigma_tree_grid_conv, x_conv, table_path, config)
    standard_conv = solve_from_sigma_grid(params, sigma_standard_grid_conv, x_conv, table_path, config)
    full_conv = solve_from_sigma_grid(params, sigma_full_grid_conv, x_conv, table_path, config)

    tree_rel, tree_status = convergence_status(float(tree_main["omega_h2"]), float(tree_conv["omega_h2"]))
    standard_rel, standard_status = convergence_status(float(standard_main["omega_h2"]), float(standard_conv["omega_h2"]))
    full_rel, full_status = convergence_status(float(full_main["omega_h2"]), float(full_conv["omega_h2"]))
    status = "ok" if {tree_status, standard_status, full_status} == {"ok"} else "warn_convergence"

    return {
        "alpha": float(alpha),
        "eta": float(alpha) / float(metadata["rho"]),
        "omega_tree": float(tree_main["omega_h2"]),
        "omega_standard": float(standard_main["omega_h2"]),
        "omega_full": float(full_main["omega_h2"]),
        "omega_full_over_standard": float(full_main["omega_h2"]) / float(standard_main["omega_h2"]),
        "tree_conv_rel": tree_rel,
        "standard_conv_rel": standard_rel,
        "full_conv_rel": full_rel,
        "x_final": config.x_final,
        "x_final_convergence": config.x_final_convergence,
        "n_x_average": config.n_x_average,
        "n_x_average_convergence": config.n_x_average_convergence,
        "status": status,
    }


def save_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_alpha_scan(metadata: dict[str, Any], config: ScanConfig, table_path: Path, workers: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grid = alpha_grid(metadata, config.pilot)
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(alpha_point_task, float(alpha), metadata, config, table_path): float(alpha)
            for alpha in grid
        }
        for future in as_completed(futures):
            alpha = futures[future]
            try:
                rows.append(future.result())
            except Exception as exc:
                rows.append(
                    {
                        "alpha": alpha,
                        "eta": alpha / float(metadata["rho"]),
                        "omega_tree": math.nan,
                        "omega_standard": math.nan,
                        "omega_full": math.nan,
                        "omega_full_over_standard": math.nan,
                        "tree_conv_rel": math.nan,
                        "standard_conv_rel": math.nan,
                        "full_conv_rel": math.nan,
                        "x_final": config.x_final,
                        "x_final_convergence": config.x_final_convergence,
                        "n_x_average": config.n_x_average,
                        "n_x_average_convergence": config.n_x_average_convergence,
                        "status": f"failed: {exc}",
                    }
                )
    rows.sort(key=lambda row: float(row["alpha"]))
    return rows


def fixed_alpha_relic_baselines(
    params: ModelParams,
    sigma_tree: float,
    config: ScanConfig,
    table_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    x_main = x_grid(config)
    cache_main = build_long_distance_thermal_cache(
        params,
        x_main,
        y_max=config.y_max,
        n_y_nodes=config.n_y_nodes,
    )
    sigma_tree_grid = np.full_like(x_main, sigma_tree, dtype=float)
    sigma_standard_grid = sigma_tree * cache_main.standard_reduced_sigma_grid
    tree_main = solve_from_sigma_grid(params, sigma_tree_grid, x_main, table_path, config)
    standard_main = solve_from_sigma_grid(params, sigma_standard_grid, x_main, table_path, config)

    x_conv = x_grid(config, convergence=True)
    cache_conv = build_long_distance_thermal_cache(
        params,
        x_conv,
        y_max=config.y_max,
        n_y_nodes=config.n_y_nodes_convergence,
    )
    sigma_tree_grid_conv = np.full_like(x_conv, sigma_tree, dtype=float)
    sigma_standard_grid_conv = sigma_tree * cache_conv.standard_reduced_sigma_grid
    tree_conv = solve_from_sigma_grid(params, sigma_tree_grid_conv, x_conv, table_path, config)
    standard_conv = solve_from_sigma_grid(params, sigma_standard_grid_conv, x_conv, table_path, config)

    return tree_main, standard_main, tree_conv, standard_conv


def compute_re_u_scan(metadata: dict[str, Any], config: ScanConfig, table_path: Path) -> list[dict[str, Any]]:
    alpha_peak = float(metadata["alpha_peak"])
    params = build_params(alpha_peak, metadata)
    sigma_tree = sigma_ann_v_tree(params)
    tree_main, standard_main, tree_conv, standard_conv = fixed_alpha_relic_baselines(params, sigma_tree, config, table_path)
    x_main = x_grid(config)
    cache_main = build_long_distance_thermal_cache(params, x_main, y_max=config.y_max, n_y_nodes=config.n_y_nodes)
    x_conv = x_grid(config, convergence=True)
    cache_conv = build_long_distance_thermal_cache(params, x_conv, y_max=config.y_max, n_y_nodes=config.n_y_nodes_convergence)

    tree_rel, tree_status = convergence_status(float(tree_main["omega_h2"]), float(tree_conv["omega_h2"]))
    standard_rel, standard_status = convergence_status(float(standard_main["omega_h2"]), float(standard_conv["omega_h2"]))

    rows: list[dict[str, Any]] = []
    for uhat_re in re_u_grid(metadata, config.pilot):
        re_u = float(uhat_re) / (float(metadata["M"]) ** 2)
        u_override = complex(re_u, float(metadata["Im_u"]))
        try:
            sigma_full_main = full_sigma_grids_from_u_values(cache_main, np.array([u_override], dtype=complex), sigma_tree)[0]
            sigma_full_conv = full_sigma_grids_from_u_values(cache_conv, np.array([u_override], dtype=complex), sigma_tree)[0]
            full_main = solve_from_sigma_grid(params, sigma_full_main, x_main, table_path, config)
            full_conv = solve_from_sigma_grid(params, sigma_full_conv, x_conv, table_path, config)
            full_rel, full_status = convergence_status(float(full_main["omega_h2"]), float(full_conv["omega_h2"]))
            status = "ok" if {tree_status, standard_status, full_status} == {"ok"} else "warn_convergence"
            rows.append(
                {
                    "uhat_re": float(uhat_re),
                    "re_u_GeV_m2": re_u,
                    "omega_tree": float(tree_main["omega_h2"]),
                    "omega_standard": float(standard_main["omega_h2"]),
                    "omega_full": float(full_main["omega_h2"]),
                    "omega_full_over_standard": float(full_main["omega_h2"]) / float(standard_main["omega_h2"]),
                    "tree_conv_rel": tree_rel,
                    "standard_conv_rel": standard_rel,
                    "full_conv_rel": full_rel,
                    "x_final": config.x_final,
                    "x_final_convergence": config.x_final_convergence,
                    "n_x_average": config.n_x_average,
                    "n_x_average_convergence": config.n_x_average_convergence,
                    "status": status,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "uhat_re": float(uhat_re),
                    "re_u_GeV_m2": re_u,
                    "omega_tree": float(tree_main["omega_h2"]),
                    "omega_standard": float(standard_main["omega_h2"]),
                    "omega_full": math.nan,
                    "omega_full_over_standard": math.nan,
                    "tree_conv_rel": tree_rel,
                    "standard_conv_rel": standard_rel,
                    "full_conv_rel": math.nan,
                    "x_final": config.x_final,
                    "x_final_convergence": config.x_final_convergence,
                    "n_x_average": config.n_x_average,
                    "n_x_average_convergence": config.n_x_average_convergence,
                    "status": f"failed: {exc}",
                }
            )
    return rows


def compute_im_u_scan(metadata: dict[str, Any], config: ScanConfig, table_path: Path) -> list[dict[str, Any]]:
    alpha_peak = float(metadata["alpha_peak"])
    params = build_params(alpha_peak, metadata)
    x_main = x_grid(config)
    x_conv = x_grid(config, convergence=True)
    cache_main = build_long_distance_thermal_cache(params, x_main, y_max=config.y_max, n_y_nodes=config.n_y_nodes)
    cache_conv = build_long_distance_thermal_cache(params, x_conv, y_max=config.y_max, n_y_nodes=config.n_y_nodes_convergence)

    rows: list[dict[str, Any]] = []
    for uhat_im in im_u_grid(metadata, config.pilot):
        im_u = -float(uhat_im) / (float(metadata["M"]) ** 2)
        u_override = complex(float(metadata["Re_u"]), im_u)
        sigma_tree = -4.0 * im_u
        try:
            sigma_tree_grid = np.full_like(x_main, sigma_tree, dtype=float)
            sigma_standard_grid = sigma_tree * cache_main.standard_reduced_sigma_grid
            sigma_full_grid = full_sigma_grids_from_u_values(cache_main, np.array([u_override], dtype=complex), sigma_tree)[0]

            sigma_tree_grid_conv = np.full_like(x_conv, sigma_tree, dtype=float)
            sigma_standard_grid_conv = sigma_tree * cache_conv.standard_reduced_sigma_grid
            sigma_full_grid_conv = full_sigma_grids_from_u_values(cache_conv, np.array([u_override], dtype=complex), sigma_tree)[0]

            tree_main = solve_from_sigma_grid(params, sigma_tree_grid, x_main, table_path, config)
            standard_main = solve_from_sigma_grid(params, sigma_standard_grid, x_main, table_path, config)
            full_main = solve_from_sigma_grid(params, sigma_full_grid, x_main, table_path, config)
            tree_conv = solve_from_sigma_grid(params, sigma_tree_grid_conv, x_conv, table_path, config)
            standard_conv = solve_from_sigma_grid(params, sigma_standard_grid_conv, x_conv, table_path, config)
            full_conv = solve_from_sigma_grid(params, sigma_full_grid_conv, x_conv, table_path, config)

            tree_rel, tree_status = convergence_status(float(tree_main["omega_h2"]), float(tree_conv["omega_h2"]))
            standard_rel, standard_status = convergence_status(float(standard_main["omega_h2"]), float(standard_conv["omega_h2"]))
            full_rel, full_status = convergence_status(float(full_main["omega_h2"]), float(full_conv["omega_h2"]))
            status = "ok" if {tree_status, standard_status, full_status} == {"ok"} else "warn_convergence"
            rows.append(
                {
                    "uhat_im": float(uhat_im),
                    "im_u_GeV_m2": im_u,
                    "omega_tree": float(tree_main["omega_h2"]),
                    "omega_standard": float(standard_main["omega_h2"]),
                    "omega_full": float(full_main["omega_h2"]),
                    "omega_full_over_standard": float(full_main["omega_h2"]) / float(standard_main["omega_h2"]),
                    "tree_conv_rel": tree_rel,
                    "standard_conv_rel": standard_rel,
                    "full_conv_rel": full_rel,
                    "x_final": config.x_final,
                    "x_final_convergence": config.x_final_convergence,
                    "n_x_average": config.n_x_average,
                    "n_x_average_convergence": config.n_x_average_convergence,
                    "status": status,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "uhat_im": float(uhat_im),
                    "im_u_GeV_m2": im_u,
                    "omega_tree": math.nan,
                    "omega_standard": math.nan,
                    "omega_full": math.nan,
                    "omega_full_over_standard": math.nan,
                    "tree_conv_rel": math.nan,
                    "standard_conv_rel": math.nan,
                    "full_conv_rel": math.nan,
                    "x_final": config.x_final,
                    "x_final_convergence": config.x_final_convergence,
                    "n_x_average": config.n_x_average,
                    "n_x_average_convergence": config.n_x_average_convergence,
                    "status": f"failed: {exc}",
                }
            )
    return rows


def max_conv(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if np.isfinite(float(row[key]))]
    return max(values) if values else math.nan


def summarize_rows(path: Path, title: str, rows: list[dict[str, Any]], x_key: str) -> None:
    lines = [title + "\n", "=" * len(title) + "\n\n"]
    lines.append(f"points: {len(rows)}\n")
    for key in ("tree_conv_rel", "standard_conv_rel", "full_conv_rel"):
        lines.append(f"max_{key}: {max_conv(rows, key):.6e}\n")
    failed = [row for row in rows if not str(row["status"]).startswith("ok") and not str(row["status"]).startswith("warn")]
    warns = [row for row in rows if str(row["status"]) == "warn_convergence"]
    lines.append(f"warn_convergence_points: {len(warns)}\n")
    lines.append(f"failed_points: {len(failed)}\n")
    for row in failed[:10]:
        lines.append(f"  {x_key}={float(row[x_key]):.8e}: {row['status']}\n")
    path.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    metadata = load_simple_yaml(args.benchmark_yaml)
    table = load_sqrt_gstar_table(args.sqrt_gstar_table)
    table_summary = inspect_sqrt_gstar_table(args.sqrt_gstar_table)
    config = build_config(args.pilot, table.heff is not None)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    alpha_rows = compute_alpha_scan(metadata, config, args.sqrt_gstar_table, args.workers)
    re_u_rows = compute_re_u_scan(metadata, config, args.sqrt_gstar_table)
    im_u_rows = compute_im_u_scan(metadata, config, args.sqrt_gstar_table)

    save_csv(
        args.output_dir / "relic_vs_alpha.csv",
        [
            "alpha",
            "eta",
            "omega_tree",
            "omega_standard",
            "omega_full",
            "omega_full_over_standard",
            "tree_conv_rel",
            "standard_conv_rel",
            "full_conv_rel",
            "x_final",
            "x_final_convergence",
            "n_x_average",
            "n_x_average_convergence",
            "status",
        ],
        alpha_rows,
    )
    save_csv(
        args.output_dir / "relic_vs_re_u.csv",
        [
            "uhat_re",
            "re_u_GeV_m2",
            "omega_tree",
            "omega_standard",
            "omega_full",
            "omega_full_over_standard",
            "tree_conv_rel",
            "standard_conv_rel",
            "full_conv_rel",
            "x_final",
            "x_final_convergence",
            "n_x_average",
            "n_x_average_convergence",
            "status",
        ],
        re_u_rows,
    )
    save_csv(
        args.output_dir / "relic_vs_im_u.csv",
        [
            "uhat_im",
            "im_u_GeV_m2",
            "omega_tree",
            "omega_standard",
            "omega_full",
            "omega_full_over_standard",
            "tree_conv_rel",
            "standard_conv_rel",
            "full_conv_rel",
            "x_final",
            "x_final_convergence",
            "n_x_average",
            "n_x_average_convergence",
            "status",
        ],
        im_u_rows,
    )

    summarize_rows(args.output_dir / "relic_vs_alpha_summary.txt", "Relic vs alpha summary", alpha_rows, "alpha")
    summarize_rows(args.output_dir / "relic_vs_re_u_summary.txt", "Relic vs re_u summary", re_u_rows, "uhat_re")
    summarize_rows(args.output_dir / "relic_vs_im_u_summary.txt", "Relic vs im_u summary", im_u_rows, "uhat_im")

    diagnostic_compare_path = args.output_dir / "diagnostic_compare_constant90.txt"
    alpha_peak_params = build_params(float(metadata["alpha_peak"]), metadata)
    compare_sigma = sigma_ann_v_tree(alpha_peak_params)
    compare_table = solve_boltzmann_from_sigma_grid(
        alpha_peak_params,
        x_grid(config),
        np.full_like(x_grid(config), compare_sigma, dtype=float),
        gstar_mode="table",
        sqrt_gstar_table=args.sqrt_gstar_table,
        use_table_heff_for_yeq=config.use_table_heff_for_yeq,
        rtol=config.rtol,
        atol=config.atol,
    )
    compare_const = solve_boltzmann_from_sigma_grid(
        alpha_peak_params,
        x_grid(config),
        np.full_like(x_grid(config), compare_sigma, dtype=float),
        gstar=90.0,
        gstar_s=90.0,
        gstar_mode="constant",
        rtol=config.rtol,
        atol=config.atol,
    )
    diagnostic_compare_path.write_text(
        "\n".join(
            [
                "Diagnostic table-vs-constant90 comparison",
                f"omega_table={float(compare_table['omega_h2']):.8e}",
                f"omega_constant90={float(compare_const['omega_h2']):.8e}",
                f"relative_shift={(float(compare_table['omega_h2']) - float(compare_const['omega_h2'])) / float(compare_table['omega_h2']):.8e}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    metadata_out = {
        "pilot": config.pilot,
        "gstar_mode_production": "table",
        "sqrt_gstar_table": str(args.sqrt_gstar_table),
        "use_table_heff_for_yeq": config.use_table_heff_for_yeq,
        "gstar_table_rows": table_summary.n_rows,
        "gstar_table_columns": table_summary.n_columns,
        "gstar_temperature_min": table_summary.temperature_min,
        "gstar_temperature_max": table_summary.temperature_max,
        "production_uses_constant90": False,
        "table_summary_columns": list(table_summary.column_labels),
        "x_initial": config.x_initial,
        "x_final": config.x_final,
        "x_final_convergence": config.x_final_convergence,
        "n_x_average": config.n_x_average,
        "n_x_average_convergence": config.n_x_average_convergence,
        "n_y_nodes": config.n_y_nodes,
        "n_y_nodes_convergence": config.n_y_nodes_convergence,
        "max_alpha_standard_conv_rel": max_conv(alpha_rows, "standard_conv_rel"),
        "max_alpha_full_conv_rel": max_conv(alpha_rows, "full_conv_rel"),
        "max_re_u_standard_conv_rel": max_conv(re_u_rows, "standard_conv_rel"),
        "max_re_u_full_conv_rel": max_conv(re_u_rows, "full_conv_rel"),
        "max_im_u_standard_conv_rel": max_conv(im_u_rows, "standard_conv_rel"),
        "max_im_u_full_conv_rel": max_conv(im_u_rows, "full_conv_rel"),
    }
    write_simple_yaml(args.output_dir / "scan_metadata.yaml", metadata_out)

    print("Production solver uses gstar_mode='table' with the Borsanyi table.")
    print(f"Table path: {args.sqrt_gstar_table}")
    print(f"use_table_heff_for_yeq={config.use_table_heff_for_yeq}")
    print("Constant-90 path disabled for production results.")
    print(f"wrote {args.output_dir / 'relic_vs_alpha.csv'}")
    print(f"wrote {args.output_dir / 'relic_vs_re_u.csv'}")
    print(f"wrote {args.output_dir / 'relic_vs_im_u.csv'}")
    print(f"wrote {args.output_dir / 'scan_metadata.yaml'}")
    print(f"wrote {diagnostic_compare_path}")


if __name__ == "__main__":
    main()
